"""Live data: real roads (OSRM), real chargers (Open Charge Map), real weather and elevation (Open-Meteo).

`build_live_network()` turns a real driving route — plus up to two alternatives — into the same
`Network` structure the planner already uses, so every algorithm (risk-calibrated label-setting,
Monte Carlo check, online adaptation) runs unchanged on live data:

    OSRM route(s) ──► polyline resampled into ≤ max_seg_km pieces (+ a break-point at every charger)
    Open-Meteo     ──► elevation of every break-point (climb / descent per piece) and trip temperature
    Open Charge Map ─► chargers within `corridor_km` of the route; each becomes a spur node whose
                       access segment is 1.3 × its distance from the road (there and back)

Every call goes through `fetch_json`, with a disk cache, time-outs and one retry. Any failure
raises `LiveDataError`; the API then falls back to the offline network and says so.

COMMERCIAL USE — read before deploying (see docs/COMMERCIAL.md):
  * the public OSRM demo server is for light, non-commercial use only → self-host OSRM (Docker)
    or use a commercial routing provider and set EVROUTE_OSRM_URL;
  * Open-Meteo's free API is for non-commercial use → a paid subscription
    (EVROUTE_METEO_URL=https://customer-api.open-meteo.com, EVROUTE_METEO_KEY=…) is needed commercially;
  * Open Charge Map needs an API key (EVROUTE_OCM_KEY) and its data has mixed licensing — keep the
    attribution returned in `meta["attribution"]` and check each data provider's licence.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .network import REGIONS, Hub, Node, Segment, finalize, haversine_km

UA = "EVRoute/3.0 (+https://github.com/parthtiwari0704-creator/AI-EV-route-planner)"


def _load_env_files():
    """Read evroute.env / .env from the project folder, however the server was started."""
    root = Path(__file__).resolve().parent.parent
    for name in (".env", "evroute.env"):
        f = root / name
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.split(" #")[0].strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ.setdefault(k.strip(), v.strip())


_load_env_files()


class LiveDataError(RuntimeError):
    pass


@dataclass
class LiveConfig:
    osrm_url: str = os.getenv("EVROUTE_OSRM_URL", "https://router.project-osrm.org")
    ocm_url: str = os.getenv("EVROUTE_OCM_URL", "https://api.openchargemap.io/v3/poi/")
    ocm_key: str = os.getenv("EVROUTE_OCM_KEY", "")
    meteo_url: str = os.getenv("EVROUTE_METEO_URL", "https://api.open-meteo.com")
    meteo_key: str = os.getenv("EVROUTE_METEO_KEY", "")
    nominatim_url: str = os.getenv("EVROUTE_NOMINATIM_URL", "https://nominatim.openstreetmap.org")
    overpass_url: str = os.getenv("EVROUTE_OVERPASS_URL", "https://overpass-api.de/api/interpreter")
    cache_path: str = os.getenv("EVROUTE_CACHE", str(Path.home() / ".evroute_cache.sqlite"))
    cache_ttl_s: int = int(os.getenv("EVROUTE_CACHE_TTL", str(6 * 3600)))
    timeout_s: float = 20.0


CFG = LiveConfig()
_lock = threading.Lock()


# ---------------------------------------------------------------- HTTP with cache
def _cache():
    con = sqlite3.connect(CFG.cache_path, check_same_thread=False)
    con.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, t REAL, v TEXT)")
    return con


def fetch_json(url: str, params: dict | None = None, ttl: int | None = None):
    """GET JSON with an on-disk cache, a time-out and one retry. Replaced by a fake in tests."""
    import requests

    params = {k: v for k, v in (params or {}).items() if v not in (None, "")}
    key = hashlib.sha256((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    ttl = CFG.cache_ttl_s if ttl is None else ttl
    with _lock:
        try:
            con = _cache()
            row = con.execute("SELECT t, v FROM c WHERE k=?", (key,)).fetchone()
            if row and time.time() - row[0] < ttl:
                return json.loads(row[1])
        except sqlite3.Error:
            con = None
    last = None
    for attempt in range(2):
        try:
            r = requests.get(url, params=params, timeout=CFG.timeout_s, headers={"User-Agent": UA})
            r.raise_for_status()
            data = r.json()
            if con is not None:
                with _lock:
                    con.execute("REPLACE INTO c VALUES (?,?,?)", (key, time.time(), json.dumps(data)))
                    con.commit()
            return data
        except Exception as e:  # noqa: BLE001 — network errors of every kind become LiveDataError
            last = e
            time.sleep(0.5 * (attempt + 1))
    raise LiveDataError(f"{url}: {last}")


# ---------------------------------------------------------------- utilities
def encode_polyline(coords: list[tuple[float, float]], precision: int = 5) -> str:
    """Google encoded-polyline (lat, lon) — the format Open Charge Map's `polyline` filter expects."""
    out, plat, plon, f = [], 0, 0, 10 ** precision
    for lat, lon in coords:
        ilat, ilon = int(round(lat * f)), int(round(lon * f))
        for d in (ilat - plat, ilon - plon):
            v = ~(d << 1) if d < 0 else d << 1
            while v >= 0x20:
                out.append(chr((0x20 | (v & 0x1F)) + 63))
                v >>= 5
            out.append(chr(v + 63))
        plat, plon = ilat, ilon
    return "".join(out)


def decode_polyline(s: str, precision: int = 5) -> list[tuple[float, float]]:
    coords, i, lat, lon, f = [], 0, 0, 0, 10 ** precision
    while i < len(s):
        vals = []
        for _ in range(2):
            shift = res = 0
            while True:
                b = ord(s[i]) - 63
                i += 1
                res |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            vals.append(~(res >> 1) if res & 1 else res >> 1)
        lat += vals[0]
        lon += vals[1]
        coords.append((lat / f, lon / f))
    return coords


def cumulative_km(coords) -> np.ndarray:
    d = [0.0]
    for (a, b), (c, e) in zip(coords[:-1], coords[1:]):
        d.append(d[-1] + haversine_km(a, b, c, e))
    return np.asarray(d)


def interp_point(coords, cum, x):
    i = int(np.clip(np.searchsorted(cum, x) - 1, 0, len(coords) - 2))
    span = max(cum[i + 1] - cum[i], 1e-9)
    f = (x - cum[i]) / span
    return (coords[i][0] + f * (coords[i + 1][0] - coords[i][0]), coords[i][1] + f * (coords[i + 1][1] - coords[i][1]))


def project(coords, cum, lat, lon):
    """Distance along the route of the closest route vertex, and the offset from it (km)."""
    arr = np.asarray(coords)
    kx = math.cos(math.radians(lat))
    d2 = ((arr[:, 0] - lat) ** 2 + ((arr[:, 1] - lon) * kx) ** 2)
    i = int(np.argmin(d2))
    return float(cum[i]), haversine_km(lat, lon, coords[i][0], coords[i][1])


def simplify(coords, n_max=120):
    if len(coords) <= n_max:
        return list(coords)
    idx = np.linspace(0, len(coords) - 1, n_max).round().astype(int)
    return [coords[i] for i in idx]


# ---------------------------------------------------------------- providers
def osrm_routes(a: tuple[float, float], b: tuple[float, float], alternatives: bool = True) -> list[dict]:
    url = f"{CFG.osrm_url.rstrip('/')}/route/v1/driving/{a[1]:.5f},{a[0]:.5f};{b[1]:.5f},{b[0]:.5f}"
    data = fetch_json(url, {"overview": "full", "geometries": "polyline", "alternatives": str(alternatives).lower(),
                            "annotations": "distance,duration"})
    if data.get("code") != "Ok" or not data.get("routes"):
        raise LiveDataError(f"OSRM: {data.get('code')} {data.get('message', '')}")
    out = []
    for r in data["routes"][:3]:
        coords = decode_polyline(r["geometry"])
        ann_d, ann_t = [], []
        for leg in r.get("legs", []):
            a_ = leg.get("annotation") or {}
            ann_d += a_.get("distance", [])
            ann_t += a_.get("duration", [])
        out.append({"coords": coords, "km": r["distance"] / 1000, "hours": r["duration"] / 3600,
                    "ann_km": np.asarray(ann_d) / 1000 if ann_d else None,
                    "ann_h": np.asarray(ann_t) / 3600 if ann_t else None})
    return out


def elevations(points: list[tuple[float, float]]) -> list[float]:
    out = []
    for i in range(0, len(points), 100):
        chunk = points[i:i + 100]
        d = fetch_json(f"{CFG.meteo_url.rstrip('/')}/v1/elevation",
                       {"latitude": ",".join(f"{p[0]:.4f}" for p in chunk),
                        "longitude": ",".join(f"{p[1]:.4f}" for p in chunk), "apikey": CFG.meteo_key}, ttl=30 * 86400)
        el = d.get("elevation")
        if not el or len(el) != len(chunk):
            raise LiveDataError("elevation: bad response")
        out += [float(e) if e is not None else 0.0 for e in el]
    return out


def forecast_temp(lat: float, lon: float, hours_ahead: float = 0.0) -> dict:
    d = fetch_json(f"{CFG.meteo_url.rstrip('/')}/v1/forecast",
                   {"latitude": f"{lat:.3f}", "longitude": f"{lon:.3f}", "forecast_days": 3, "timezone": "auto",
                    "hourly": "temperature_2m,wind_speed_10m,wind_direction_10m", "apikey": CFG.meteo_key}, ttl=3600)
    h = d.get("hourly") or {}
    temps = h.get("temperature_2m")
    if not temps:
        raise LiveDataError("forecast: no temperature")
    i = int(min(len(temps) - 1, max(0, round(hours_ahead))))
    return {"temp_c": float(temps[i]), "wind_ms": float((h.get("wind_speed_10m") or [0])[i]) / 3.6}


PRICE_RE = re.compile(r"(\d+[.,]\d+)\s*(?:€|eur|euro)?\s*/?\s*kwh", re.I)


def parse_price(text: str | None, default: float) -> float:
    if not text:
        return default
    m = PRICE_RE.search(text)
    if not m:
        return default
    v = float(m.group(1).replace(",", "."))
    return v if 0.05 <= v <= 60 else default


def _conn_kw(c: dict) -> float:
    """Power of one connection; many listings (especially in India) leave PowerKW empty, so infer it
    from the charging level / current type: DC fast ≈ 50 kW, AC level 2 ≈ 7.4 kW."""
    if c.get("PowerKW"):
        return float(c["PowerKW"])
    level = c.get("LevelID") or (c.get("Level") or {}).get("ID")
    current = c.get("CurrentTypeID") or (c.get("CurrentType") or {}).get("ID")
    if level == 3 or current == 30:
        return 50.0
    if level == 2:
        return 7.4
    return 0.0


def ocm_chargers(route_coords, corridor_km: float = 5.0, min_kw: float = 7.0, max_results: int = 1000,
                 default_price: float = 0.59) -> list[dict]:
    if not CFG.ocm_key:
        raise LiveDataError("Open Charge Map needs an API key: set EVROUTE_OCM_KEY (free registration)")
    # no server-side power filter: listings with an unknown power would be dropped
    data = fetch_json(CFG.ocm_url, {"output": "json", "compact": "true", "verbose": "false", "key": CFG.ocm_key,
                                    "polyline": encode_polyline(simplify(route_coords)), "distance": corridor_km,
                                    "distanceunit": "KM", "maxresults": max_results})
    if not isinstance(data, list):
        raise LiveDataError("Open Charge Map: unexpected response")
    out = []
    for p in data:
        a = p.get("AddressInfo") or {}
        conns = p.get("Connections") or []
        kws = [_conn_kw(c) for c in conns]
        if not kws or max(kws) < min_kw or a.get("Latitude") is None:
            continue
        st = p.get("StatusType") or {}
        if st.get("IsOperational") is False:
            continue
        ports = sum(int(c.get("Quantity") or 1) for c, k in zip(conns, kws) if k >= min_kw)
        out.append({"id": p.get("ID"), "name": a.get("Title") or "Charger", "lat": float(a["Latitude"]),
                    "lon": float(a["Longitude"]), "power_kw": float(max(kws)),
                    "ports": int(p.get("NumberOfPoints") or ports or 1),
                    "price": parse_price(p.get("UsageCost"), default_price),
                    "operator": ((p.get("OperatorInfo") or {}).get("Title")), "usage_cost": p.get("UsageCost")})
    return out


KW_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(kw|w)?", re.I)


def _osm_kw(tags: dict) -> tuple[float, bool]:
    """Best power estimate for an OSM charging station → (kW, known?)."""
    best = 0.0
    for k, v in tags.items():
        if k.startswith("socket:") and k.endswith(":output"):
            for m in KW_RE.finditer(str(v)):
                x = float(m.group(1).replace(",", "."))
                if (m.group(2) or "").lower() == "w" or x > 1000:
                    x /= 1000
                best = max(best, x)
    if best:
        return best, True
    sockets = " ".join(k for k in tags if k.startswith("socket:"))
    if any(t in sockets for t in ("ccs", "chademo", "type2_combo", "gb_t", "gbt")):
        return 50.0, False
    if "type2" in sockets or "type1" in sockets:
        return 7.4, False
    return 15.0, False            # unknown: conservative guess


def osm_chargers(route_coords, corridor_km: float = 5.0, min_kw: float = 7.0, default_price: float = 22.0) -> list[dict]:
    """Charging stations mapped in OpenStreetMap (amenity=charging_station) along the route, via Overpass.
    OSM covers many Indian networks that Open Charge Map misses. Data © OpenStreetMap contributors (ODbL)."""
    pts = simplify(route_coords, 90)
    line = ",".join(f"{a:.4f},{b:.4f}" for a, b in pts)
    q = (f'[out:json][timeout:60];(node(around:{int(corridor_km * 1000)},{line})["amenity"="charging_station"];'
         f'way(around:{int(corridor_km * 1000)},{line})["amenity"="charging_station"];);out center tags;')
    data = fetch_json(CFG.overpass_url, {"data": q}, ttl=24 * 3600)
    out = []
    for e in data.get("elements", []):
        lat = e.get("lat") or (e.get("center") or {}).get("lat")
        lon = e.get("lon") or (e.get("center") or {}).get("lon")
        if lat is None:
            continue
        t = e.get("tags", {})
        kw, known = _osm_kw(t)
        if kw < min_kw:
            continue
        try:
            ports = int(str(t.get("capacity", "1")).split(";")[0])
        except ValueError:
            ports = 1
        name = t.get("name") or t.get("operator") or t.get("brand") or "Charging station"
        out.append({"id": f"osm{e.get('id')}", "name": name + ("" if known else " (power est.)"), "lat": float(lat),
                    "lon": float(lon), "power_kw": kw, "ports": max(1, ports),
                    "price": parse_price(t.get("charge"), default_price), "operator": t.get("operator"),
                    "usage_cost": t.get("charge")})
    return out


def merge_chargers(a: list[dict], b: list[dict], within_m: float = 150) -> list[dict]:
    """Add stations from b that are not already in a (same place within `within_m`)."""
    out = list(a)
    for c in b:
        if all(haversine_km(c["lat"], c["lon"], x["lat"], x["lon"]) * 1000 > within_m for x in out):
            out.append(c)
    return out


def geocode(q: str) -> tuple[float, float, str]:
    """Offline city list first (both regions), then Nominatim (light use only; self-host commercially)."""
    from .europe import EU_CITIES
    from .network import CITIES

    for tab in (CITIES, EU_CITIES):
        for name, v in tab.items():
            if name.lower() == q.strip().lower():
                return v[0], v[1], name
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$", q)
    if m:
        return float(m.group(1)), float(m.group(2)), q
    d = fetch_json(f"{CFG.nominatim_url.rstrip('/')}/search", {"q": q, "format": "json", "limit": 1}, ttl=30 * 86400)
    if not d:
        raise LiveDataError(f"place not found: {q}")
    return float(d[0]["lat"]), float(d[0]["lon"]), d[0].get("display_name", q)


# ---------------------------------------------------------------- live network
def _road_class(kmh: float, region: str) -> str:
    if region == "eu":
        return "motorway" if kmh >= 90 else ("trunk" if kmh >= 55 else "urban")
    return "expressway" if kmh >= 85 else ("nh" if kmh >= 45 else "urban")


def build_live_network(origin: str, dest: str, region: str = "eu", max_seg_km: float = 40.0,
                       corridor_km: float = 5.0, min_kw: float = 7.0, alternatives: bool = True):
    """Return (network, origin node, dest node, meta)."""
    t0 = time.time()
    oa, ob = geocode(origin), geocode(dest)
    routes = osrm_routes(oa[:2], ob[:2], alternatives)
    reg = REGIONS[region]
    all_coords = [c for r in routes for c in r["coords"]]
    price0 = 0.59 if region == "eu" else 22.0
    found, errors = {}, []
    try:
        found["Open Charge Map"] = ocm_chargers(routes[0]["coords"], corridor_km, min_kw, default_price=price0)
    except LiveDataError as e:
        errors.append(str(e))
    try:
        found["OpenStreetMap"] = osm_chargers(routes[0]["coords"], corridor_km, min_kw, default_price=price0)
    except LiveDataError as e:
        errors.append(str(e))
    if not found:
        raise LiveDataError("; ".join(errors) or "no charger source available")
    chargers = merge_chargers(found.get("Open Charge Map", []), found.get("OpenStreetMap", []))
    nodes: list[Node] = [Node(0, oa[2].split(",")[0], oa[0], oa[1], 0.0, True, None),
                         Node(1, ob[2].split(",")[0], ob[0], ob[1], 0.0, True, None)]
    segs: list[Segment] = []
    meta = {"routes": [], "chargers": len(chargers), "by_source": {k: len(v) for k, v in found.items()},
            "source_errors": errors, "sources": ["OSRM", *found, "Open-Meteo"],
            "attribution": ["Routing © OSRM / OpenStreetMap contributors (ODbL)",
                            "Charging data © Open Charge Map contributors (mixed licences, see openchargemap.org)",
                            "Charging stations © OpenStreetMap contributors (ODbL), via Overpass API",
                            "Weather & elevation: Open-Meteo.com (CC BY 4.0)"]}
    pending = []  # (node_id, lat, lon) whose elevation is still unknown
    pending += [(0, oa[0], oa[1]), (1, ob[0], ob[1])]
    used_chargers = {}
    for ri, r in enumerate(routes):
        coords = r["coords"]
        cum = cumulative_km(coords)
        total = float(cum[-1])
        scale = r["km"] / max(total, 1e-9)  # OSRM length vs polyline length
        cuts = set(np.linspace(0, total, max(1, math.ceil(total / max_seg_km)) + 1).round(3).tolist())
        snapped = []
        for c in chargers:
            x, off = project(coords, cum, c["lat"], c["lon"])
            if off <= corridor_km and 0.5 < x < total - 0.5:
                cuts.add(round(x, 3))
                snapped.append((round(x, 3), off, c))
        cuts = sorted(cuts)
        chain = [0]
        for x in cuts[1:-1]:
            lat, lon = interp_point(coords, cum, x)
            nodes.append(Node(len(nodes), f"Route {ri + 1} km {x * scale:.0f}", lat, lon, 0.0, False, None))
            pending.append((nodes[-1].id, lat, lon))
            chain.append(nodes[-1].id)
        chain.append(1)
        # speed per piece from OSRM annotations (fallback: route average)
        v_avg = r["km"] / max(r["hours"], 1e-6)
        if r["ann_km"] is not None and len(r["ann_km"]) == len(coords) - 1:
            ck = np.concatenate([[0], np.cumsum(r["ann_km"])])
            ch = np.concatenate([[0], np.cumsum(r["ann_h"])])
        else:
            ck = ch = None
        x_of = dict(zip(chain, cuts))
        for u, w in zip(chain[:-1], chain[1:]):
            xa, xb = x_of[u], x_of[w]
            km = (xb - xa) * scale
            if ck is not None:
                hrs = np.interp(xb * scale, ck, ch) - np.interp(xa * scale, ck, ch)
                kmh = km / max(hrs, 1e-6)
            else:
                kmh = v_avg
            road = _road_class(kmh, region)
            for x, y in ((u, w), (w, u)):
                segs.append(Segment(x, y, km, road, 0.0, 0.0, 0.0, f"route{ri + 1}"))
        # charger spurs
        node_at = {x: n for n, x in x_of.items()}
        for x, off, c in snapped:
            base = node_at.get(x)
            if base is None:
                continue
            key = c.get("id") or (c["lat"], c["lon"])
            if key in used_chargers:
                hid = used_chargers[key]
            else:
                hub = Hub(power_kw=c["power_kw"], ports=max(1, int(c["ports"])), price_rs_kwh=c["price"], busy=0.6)
                nodes.append(Node(len(nodes), c["name"], c["lat"], c["lon"], 0.0, False, hub))
                pending.append((nodes[-1].id, c["lat"], c["lon"]))
                hid = nodes[-1].id
                used_chargers[key] = hid
            spur = max(0.3, 1.3 * off)
            for x_, y_ in ((base, hid), (hid, base)):
                segs.append(Segment(x_, y_, spur, "urban", 0.0, 0.0, 0.0, "access"))
        meta["routes"].append({"km": r["km"], "hours": r["hours"], "chargers_on_route": len(snapped)})
    # elevations → climb / descent per segment
    el = elevations([(p[1], p[2]) for p in pending])
    for (nid, _, _), e in zip(pending, el):
        nodes[nid].elev = e
    for s in segs:
        dh = nodes[s.b].elev - nodes[s.a].elev
        rough = 0.5 * s.km  # sub-sample rolling terrain not resolved by break-points (m)
        s.gain_m, s.loss_m = max(dh, 0) + rough / 2, max(-dh, 0) + rough / 2
        s.alt_m = (nodes[s.a].elev + nodes[s.b].elev) / 2
    mid = interp_point(routes[0]["coords"], cumulative_km(routes[0]["coords"]), cumulative_km(routes[0]["coords"])[-1] / 2)
    meta["midpoint"] = mid
    meta["origin"], meta["dest"] = oa[2], ob[2]
    meta["build_s"] = round(time.time() - t0, 2)
    meta["bbox"] = [min(c[0] for c in all_coords), min(c[1] for c in all_coords),
                    max(c[0] for c in all_coords), max(c[1] for c in all_coords)]
    net = finalize(nodes, segs, region=reg, scenario="live")
    return net, 0, 1, meta
