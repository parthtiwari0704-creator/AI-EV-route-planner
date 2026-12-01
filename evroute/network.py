"""Indian intercity highway network with elevation and charging hubs.

43 cities connected along major national-highway / expressway corridors (plus the ordinary
national highways that run parallel to expressways, which two-wheelers must use). Each corridor is
split into segments of ≤45 km through intermediate highway waypoints, so that charging hubs
can sit between cities, as on real highways.

Data provenance (be explicit in any publication):
  * city coordinates and elevations: approximate public values;
  * road length = great-circle distance × a detour factor per road class (expressway 1.12,
    national highway 1.22, urban 1.30, hill 1.60);
  * intermediate elevation, terrain roughness and charging hubs are SYNTHETIC (seeded).
`load_osm_network()` documents how to swap in an OpenStreetMap road graph and a real charger
list for the final study.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CITIES = {  # name: (lat, lon, elevation m, size 1=metro 2=large 3=other)
    "Delhi": (28.6139, 77.2090, 216, 1), "Gurugram": (28.4595, 77.0266, 217, 1), "Noida": (28.5355, 77.3910, 200, 1),
    "Faridabad": (28.4089, 77.3178, 198, 2), "Ghaziabad": (28.6692, 77.4538, 214, 2), "Meerut": (28.9845, 77.7064, 219, 2),
    "Panipat": (29.3909, 76.9635, 219, 3), "Karnal": (29.6857, 76.9905, 245, 3), "Ambala": (30.3782, 76.7767, 264, 3),
    "Chandigarh": (30.7333, 76.7794, 321, 2), "Ludhiana": (30.9010, 75.8573, 244, 2), "Amritsar": (31.6340, 74.8723, 234, 2),
    "Shimla": (31.1048, 77.1734, 2206, 3), "Haridwar": (29.9457, 78.1642, 314, 3), "Dehradun": (30.3165, 78.0322, 640, 2),
    "Jaipur": (26.9124, 75.7873, 431, 1), "Ajmer": (26.4499, 74.6399, 480, 3), "Udaipur": (24.5854, 73.7125, 598, 2),
    "Jodhpur": (26.2389, 73.0243, 231, 2), "Kota": (25.2138, 75.8648, 271, 3), "Agra": (27.1767, 78.0081, 171, 2),
    "Mathura": (27.4924, 77.6737, 174, 3), "Aligarh": (27.8974, 78.0880, 178, 3), "Kanpur": (26.4499, 80.3319, 126, 2),
    "Lucknow": (26.8467, 80.9462, 123, 1), "Prayagraj": (25.4358, 81.8463, 98, 2), "Varanasi": (25.3176, 82.9739, 81, 2),
    "Gwalior": (26.2183, 78.1828, 211, 2), "Jhansi": (25.4484, 78.5685, 285, 3), "Bhopal": (23.2599, 77.4126, 527, 1),
    "Indore": (22.7196, 75.8577, 553, 1), "Ahmedabad": (23.0225, 72.5714, 53, 1), "Vadodara": (22.3072, 73.1812, 39, 2),
    "Surat": (21.1702, 72.8311, 13, 1), "Mumbai": (19.0760, 72.8777, 14, 1), "Pune": (18.5204, 73.8567, 560, 1),
    "Nashik": (19.9975, 73.7898, 584, 2), "Nagpur": (21.1458, 79.0882, 310, 1), "Hyderabad": (17.3850, 78.4867, 542, 1),
    "Bangalore": (12.9716, 77.5946, 920, 1), "Chennai": (13.0827, 80.2707, 6, 1), "Mysuru": (12.2958, 76.6394, 763, 2),
    "Dhule": (20.9042, 74.7749, 250, 3),
}

# corridor: (city A, city B, road class, terrain roughness in metres of up-and-down per km)
CORRIDORS = [
    ("Delhi", "Gurugram", "urban", 1), ("Delhi", "Noida", "urban", 1), ("Delhi", "Faridabad", "urban", 1),
    ("Delhi", "Ghaziabad", "urban", 1), ("Delhi", "Meerut", "expressway", 1), ("Delhi", "Panipat", "nh", 1),
    ("Panipat", "Karnal", "nh", 1), ("Karnal", "Ambala", "nh", 1), ("Ambala", "Chandigarh", "nh", 1.5),
    ("Ambala", "Ludhiana", "nh", 1), ("Ludhiana", "Amritsar", "nh", 1), ("Chandigarh", "Shimla", "hill", 18),
    ("Meerut", "Haridwar", "nh", 2), ("Haridwar", "Dehradun", "hill", 8), ("Gurugram", "Jaipur", "nh", 3),
    ("Jaipur", "Ajmer", "nh", 3), ("Ajmer", "Udaipur", "nh", 6), ("Ajmer", "Jodhpur", "nh", 3),
    ("Udaipur", "Ahmedabad", "nh", 6), ("Jaipur", "Agra", "nh", 2), ("Jaipur", "Kota", "nh", 3),
    ("Kota", "Indore", "nh", 4), ("Noida", "Agra", "expressway", 1), ("Faridabad", "Mathura", "nh", 1),
    ("Mathura", "Agra", "nh", 1), ("Ghaziabad", "Aligarh", "nh", 1), ("Aligarh", "Agra", "nh", 1),
    ("Agra", "Lucknow", "expressway", 1), ("Kanpur", "Lucknow", "nh", 1), ("Agra", "Gwalior", "nh", 3),
    ("Gwalior", "Jhansi", "nh", 4), ("Jhansi", "Bhopal", "nh", 5), ("Jhansi", "Kanpur", "nh", 2),
    ("Kanpur", "Prayagraj", "nh", 1), ("Prayagraj", "Varanasi", "nh", 1), ("Lucknow", "Varanasi", "nh", 1),
    ("Bhopal", "Indore", "nh", 4), ("Indore", "Ahmedabad", "nh", 5), ("Ahmedabad", "Vadodara", "expressway", 1),
    ("Vadodara", "Surat", "nh", 1), ("Surat", "Mumbai", "nh", 3), ("Mumbai", "Pune", "expressway", 10),
    ("Mumbai", "Nashik", "nh", 9), ("Pune", "Nashik", "nh", 6), ("Nashik", "Dhule", "nh", 4), ("Dhule", "Indore", "nh", 6),
    ("Bhopal", "Nagpur", "nh", 6), ("Nagpur", "Hyderabad", "nh", 4), ("Hyderabad", "Bangalore", "nh", 4),
    ("Bangalore", "Chennai", "nh", 3), ("Bangalore", "Mysuru", "nh", 4), ("Pune", "Hyderabad", "nh", 4),
    ("Pune", "Bangalore", "nh", 5),
    # ordinary national highways running parallel to expressways (two-wheelers are banned on expressways)
    ("Mumbai", "Pune", "nh", 12), ("Ahmedabad", "Vadodara", "nh", 1), ("Ghaziabad", "Meerut", "nh", 1),
    ("Agra", "Kanpur", "nh", 1),
]
# Fast chargers in India cluster on the busiest national corridors (Golden Quadrilateral, NH-44,
# NH-48, major expressways); hubs are placed more densely there.
MAJOR = {("Delhi", "Gurugram"), ("Gurugram", "Jaipur"), ("Jaipur", "Ajmer"), ("Ajmer", "Udaipur"), ("Udaipur", "Ahmedabad"),
         ("Ahmedabad", "Vadodara"), ("Vadodara", "Surat"), ("Surat", "Mumbai"), ("Mumbai", "Pune"), ("Pune", "Bangalore"),
         ("Bangalore", "Chennai"), ("Hyderabad", "Bangalore"), ("Nagpur", "Hyderabad"), ("Delhi", "Panipat"),
         ("Panipat", "Karnal"), ("Karnal", "Ambala"), ("Ambala", "Chandigarh"), ("Noida", "Agra"), ("Agra", "Lucknow"),
         ("Delhi", "Meerut"), ("Kanpur", "Lucknow"), ("Kanpur", "Prayagraj"), ("Prayagraj", "Varanasi")}
PARALLEL = {("Mumbai", "Pune"), ("Ahmedabad", "Vadodara")}
DETOUR = {"expressway": 1.12, "nh": 1.22, "urban": 1.30, "hill": 1.60,
          "motorway": 1.18, "trunk": 1.25, "shuttle": 1.0}
# effective free-flow speeds (km/h); `shuttle` includes check-in and loading (Channel Tunnel ≈ 1.2 h for 44 km)
FREE_SPEED = {"expressway": 95.0, "nh": 75.0, "urban": 35.0, "hill": 32.0,
              "motorway": 112.0, "trunk": 82.0, "shuttle": 37.0}


@dataclass(frozen=True)
class RegionSpec:
    key: str
    name: str
    currency: str            # ISO code
    symbol: str
    value_of_time: float     # per hour, in local currency
    socket_price: float      # per kWh for portable-charger top-ups
    tod: str = "india"       # tariff profile

    def tod_multiplier(self, hour: float) -> float:
        h = hour % 24
        if self.tod == "india":   # illustrative: +20 % evening peak, −15 % at night
            return 1.2 if 18 <= h < 23 else (0.85 if h < 6 else 1.0)
        # Europe: most motorway CPOs charge flat per-kWh prices; a few apply a mild peak surcharge
        return 1.05 if 17 <= h < 20 else 1.0


REGIONS = {"in": RegionSpec("in", "India", "INR", "₹", 300.0, 10.0, "india"),
           "eu": RegionSpec("eu", "Europe", "EUR", "€", 20.0, 0.35, "eu")}


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


@dataclass
class Hub:
    power_kw: float
    ports: int
    price_rs_kwh: float
    busy: float          # relative demand (arrival rate scale)


@dataclass
class Node:
    id: int
    name: str
    lat: float
    lon: float
    elev: float
    is_city: bool
    hub: Hub | None = None


@dataclass
class Segment:
    a: int
    b: int
    km: float
    road: str
    gain_m: float
    loss_m: float
    alt_m: float
    corridor: str


@dataclass
class Network:
    nodes: list[Node]
    segs: list[Segment]
    adj: dict[int, list[int]] = field(default_factory=dict)   # node -> segment indices (directed)
    region: RegionSpec = field(default_factory=lambda: REGIONS["in"])
    country: dict[int, str] = field(default_factory=dict)     # node -> ISO country code (Europe)
    scenario: str = "current"

    def city(self, name: str) -> int:
        for n in self.nodes:
            if n.is_city and n.name.lower() == name.lower():
                return n.id
        raise KeyError(name)

    @property
    def cities(self) -> list[str]:
        return sorted(n.name for n in self.nodes if n.is_city)

    def stations_df(self) -> pd.DataFrame:
        return pd.DataFrame([{"id": n.id, "name": n.name, "lat": n.lat, "lon": n.lon, "power_kw": n.hub.power_kw,
                              "ports": n.hub.ports, "price_rs_kwh": n.hub.price_rs_kwh} for n in self.nodes if n.hub])

    def tod(self, hour: float) -> float:
        return self.region.tod_multiplier(hour)

    def nearest_node(self, lat: float, lon: float, cities_only: bool = False) -> int:
        best, bd = -1, float("inf")
        for n in self.nodes:
            if cities_only and not n.is_city:
                continue
            d = haversine_km(lat, lon, n.lat, n.lon)
            if d < bd:
                best, bd = n.id, d
        return best


def build_network(seed: int = 7, hub_prob: float = 0.35, max_seg_km: float = 45.0) -> Network:
    rng = np.random.default_rng(seed)
    nodes: list[Node] = []
    for name, (lat, lon, el, size) in CITIES.items():
        hub = Hub(power_kw=float(rng.choice([60, 120]) if size == 1 else rng.choice([30, 60])),
                  ports=int(rng.integers(3, 7) if size == 1 else rng.integers(1, 4)),
                  price_rs_kwh=float(round(rng.uniform(18, 24), 1)), busy=float(rng.uniform(0.8, 1.6) if size == 1 else rng.uniform(0.4, 1.0)))
        nodes.append(Node(len(nodes), name, lat, lon, el, True, hub))
    segs: list[Segment] = []
    for a_name, b_name, road, rough in CORRIDORS:
        A, B = nodes[list(CITIES).index(a_name)], nodes[list(CITIES).index(b_name)]
        road_km = haversine_km(A.lat, A.lon, B.lat, B.lon) * DETOUR[road]
        k = max(1, math.ceil(road_km / max_seg_km))
        chain = [A.id]
        # perpendicular offset so the drawn road is not a ruler-straight line
        bend = rng.normal(0, 0.04)
        for j in range(1, k):
            f = j / k
            lat = A.lat + f * (B.lat - A.lat) + bend * math.sin(math.pi * f) * (B.lon - A.lon)
            lon = A.lon + f * (B.lon - A.lon) - bend * math.sin(math.pi * f) * (B.lat - A.lat)
            base = A.elev + f * (B.elev - A.elev)
            elev = max(0.0, base + rng.normal(0, rough * 6))
            hub = None
            p_hub = min(0.9, hub_prob * 1.7) if (a_name, b_name) in MAJOR else hub_prob
            if rng.uniform() < p_hub:
                hub = Hub(power_kw=float(rng.choice([30, 60, 60, 120])), ports=int(rng.integers(1, 4)),
                          price_rs_kwh=float(round(rng.uniform(19, 26), 1)), busy=float(rng.uniform(0.2, 0.8)))
            tag = " Expwy" if road == "expressway" else (" NH" if (a_name, b_name) in PARALLEL else "")
            nm = f"{a_name}–{b_name}{tag} km {round(f * road_km)}"
            nodes.append(Node(len(nodes), nm, lat, lon, elev, False, hub))
            chain.append(nodes[-1].id)
        chain.append(B.id)
        seg_km = road_km / k
        for u, w in zip(chain[:-1], chain[1:]):
            dh = nodes[w].elev - nodes[u].elev
            rough_m = rough * seg_km * rng.uniform(0.6, 1.4)  # rolling terrain: up and down
            for x, y, sgn in ((u, w, 1), (w, u, -1)):
                d = sgn * dh
                segs.append(Segment(x, y, seg_km, road, max(d, 0) + rough_m / 2, max(-d, 0) + rough_m / 2,
                                    (nodes[u].elev + nodes[w].elev) / 2, f"{a_name}–{b_name}"))
    adj: dict[int, list[int]] = {n.id: [] for n in nodes}
    for i, s in enumerate(segs):
        adj[s.a].append(i)
    return Network(nodes, segs, adj)


SOCKET_PRICE_RS_KWH = 10.0


def finalize(nodes: list[Node], segs: list[Segment], **kw) -> Network:
    adj: dict[int, list[int]] = {n.id: [] for n in nodes}
    for i, s in enumerate(segs):
        adj[s.a].append(i)
    return Network(nodes, segs, adj, **kw)


def charge_point(node: Node, veh) -> Hub | None:
    """Where a given vehicle can charge at this node.

    Cars: only public fast-charging hubs. Two-wheelers: any hub (limited by their on-board charger)
    and, at every highway waypoint, an ordinary 15 A socket at a dhaba / petrol pump using the
    portable charger — how intercity scooter trips are actually done in India."""
    if node.hub is not None:
        return node.hub
    if getattr(veh, "portable_kw", 0) > 0 and veh.region == "in":
        return Hub(power_kw=veh.portable_kw, ports=1, price_rs_kwh=SOCKET_PRICE_RS_KWH, busy=0.0)
    return None


def load_stations_csv(path: str) -> pd.DataFrame:
    """Real charger list → DataFrame(name, lat, lon, power_kw, ports, price_rs_kwh).
    Accepts the original repo's `Station, Latitude, Longitude` columns; missing fields get defaults."""
    df = pd.read_csv(path)
    ren = {"Station": "name", "Latitude": "lat", "Longitude": "lon"}
    df = df.rename(columns={k: v for k, v in ren.items() if k in df})
    for c, dflt in (("power_kw", 60.0), ("ports", 2), ("price_rs_kwh", 21.0)):
        if c not in df:
            df[c] = dflt
    return df[["name", "lat", "lon", "power_kw", "ports", "price_rs_kwh"]]


def load_osm_network(place: str):  # pragma: no cover - needs internet + osmnx
    """For the final study: real road graph from OpenStreetMap with elevations.

        import osmnx as ox
        G = ox.graph_from_place(place, network_type="drive")
        G = ox.elevation.add_node_elevations_raster(G, "srtm.tif")   # SRTM DEM
        G = ox.add_edge_grades(G)
    Map edges to Segment(km=length/1000, gain/loss from grades, road from `highway` tag) and
    snap chargers from `load_stations_csv` to the nearest node.
    """
    raise NotImplementedError("Install osmnx and follow the docstring; not used in the bundled experiments.")
