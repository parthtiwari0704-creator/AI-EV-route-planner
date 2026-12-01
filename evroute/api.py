"""EVRoute REST API — drivers (B2C), fleets (B2B) and developers (API keys).

Authentication: `Authorization: Bearer <session token>` (web app) or `X-API-Key: evr_live_…` (fleet /
enterprise integrations). Anonymous planning is allowed with a per-IP rate limit. Interactive docs:
/docs (OpenAPI).
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, store
from .pipeline import ART, PAPER
from .service import PlanError, dispatch, model_conf, network, plan_trip
from .vehicles import VEHICLES

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="EVRoute API", version=__version__,
              description="Risk-calibrated EV route & charging planning for India and Europe — drivers, fleets, developers.")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("EVROUTE_CORS", "*").split(","), allow_methods=["*"],
                   allow_headers=["*"])

Region = Literal["in", "eu"]
Scenario = Literal["current", "afir"]
METRICS = defaultdict(int)


# ---------------------------------------------------------------- rate limiting & auth
class RateLimiter:
    def __init__(self, n: int, per_s: float):
        self.n, self.per = n, per_s
        self.hits: dict[str, deque] = defaultdict(deque)

    def ok(self, key: str) -> bool:
        now, q = time.time(), self.hits[key]
        while q and now - q[0] > self.per:
            q.popleft()
        if len(q) >= self.n:
            return False
        q.append(now)
        return True


ANON = RateLimiter(int(os.getenv("EVROUTE_ANON_PER_MIN", "20")), 60)
KEYED = RateLimiter(int(os.getenv("EVROUTE_KEY_PER_MIN", "600")), 60)


def principal(request: Request, authorization: str | None = Header(None), x_api_key: str | None = Header(None)) -> dict | None:
    if x_api_key:
        p = store.org_from_api_key(x_api_key)
        if not p:
            raise HTTPException(401, "invalid API key")
        if not store.PLANS[p["plan"]]["api"]:
            raise HTTPException(403, "API access needs the Fleet or Enterprise plan")
        if not KEYED.ok(x_api_key[:20]):
            raise HTTPException(429, "rate limit exceeded")
        return p
    if authorization and authorization.lower().startswith("bearer "):
        u = store.user_from_token(authorization[7:].strip())
        if not u:
            raise HTTPException(401, "session expired — please log in again")
        return {"org_id": u["org_id"], "user_id": u["id"], "plan": u["plan"], "user": u, "via": "session"}
    ip = request.client.host if request.client else "anon"
    if not ANON.ok(ip):
        raise HTTPException(429, "too many requests — create a free account for higher limits")
    return None


def require_user(p: dict | None = Depends(principal)) -> dict:
    if p is None:
        raise HTTPException(401, "login or API key required")
    return p


def require_fleet(p: dict = Depends(require_user)) -> dict:
    if store.PLANS[p["plan"]]["fleet_vehicles"] <= 0:
        raise HTTPException(403, "fleet features need the Fleet plan (upgrade in Account)")
    return p


# ---------------------------------------------------------------- public
@app.get("/api/healthz")
def healthz() -> dict:
    from .live import CFG

    return {"ok": True, "version": __version__, "live_key_loaded": bool(CFG.ocm_key)}


@app.get("/api/metrics")
def metrics() -> dict:
    return dict(METRICS)


@app.get("/api/pricing")
def pricing() -> dict:
    return store.PLANS


@app.get("/api/meta")
def meta(region: Region = "in", scenario: Scenario = "current") -> dict[str, Any]:
    net = network(region, scenario)
    _, conf = model_conf()
    from .vehicles import REGION_VEHICLES

    return {
        "region": region, "scenario": scenario, "currency": net.region.currency, "symbol": net.region.symbol,
        "value_of_time": net.region.value_of_time,
        "cities": [{"name": n.name, "lat": n.lat, "lon": n.lon, "country": net.country.get(n.id)} for n in net.nodes if n.is_city],
        "hubs": [{"name": n.name, "lat": n.lat, "lon": n.lon, "kw": n.hub.power_kw, "ports": n.hub.ports,
                  "price": n.hub.price_rs_kwh, "city": n.is_city} for n in net.nodes if n.hub],
        "roads": [[[net.nodes[s.a].lat, net.nodes[s.a].lon], [net.nodes[s.b].lat, net.nodes[s.b].lon], s.road]
                  for s in net.segs[::2]],
        "vehicles": [{"key": k, "name": VEHICLES[k].name, "kwh": VEHICLES[k].battery_kwh, "dc_kw": VEHICLES[k].max_dc_kw,
                      "kind": VEHICLES[k].kind, "heat_pump": VEHICLES[k].heat_pump} for k in REGION_VEHICLES[region]],
        "conformal": {k: {str(a): conf.factor(a, k) for a in (0.2, 0.1, 0.05, 0.01)} for k in ("car", "2w", "van")},
    }


class PlanIn(BaseModel):
    origin: str = Field(..., max_length=120)
    dest: str = Field(..., max_length=120)
    region: Region = "in"
    scenario: Scenario = "current"
    vehicle: str = "nexon"
    soc: float = Field(0.9, ge=0.15, le=1.0)
    temp: float | None = Field(None, ge=-35, le=50)
    hour: float = Field(7, ge=0, lt=24)
    alpha: float = Field(0.05, gt=0, lt=0.5)
    value_of_time: float | None = Field(None, ge=0, le=5000)
    simulate: int = Field(200, ge=0, le=1000)
    payload: float | None = Field(None, ge=0, le=1500)
    live: bool = False
    save: bool = True


@app.post("/api/plan")
def plan(body: PlanIn, p: dict | None = Depends(principal)) -> dict[str, Any]:
    if p is not None:
        ok, left = store.consume_quota(p["org_id"], p["plan"])
        if not ok:
            raise HTTPException(429, "daily plan quota reached — upgrade your plan")
    if body.vehicle not in VEHICLES:
        raise HTTPException(400, "unknown vehicle")
    try:
        res = plan_trip(body.origin, body.dest, body.vehicle, body.region, body.scenario, body.soc, body.temp, body.hour,
                        body.alpha, body.value_of_time, body.simulate, body.payload, body.live)
    except PlanError as e:
        raise HTTPException(400, str(e))
    except KeyError as e:
        raise HTTPException(400, f"unknown city {e}")
    METRICS["plans"] += 1
    if p is not None and body.save and res["risk_aware"].get("feasible"):
        r = res["risk_aware"]
        summ = {k: r[k] for k in ("km", "total_h", "cost", "arrive_soc")}
        summ.update(stops=len(r["stops"]), currency=res["currency"], vehicle=VEHICLES[body.vehicle].name,
                    stranded_pct=r.get("sim", {}).get("stranded_pct"))
        res["trip_id"] = store.save_trip(p.get("user_id"), p["org_id"], body.region, f"{res['origin']} → {res['dest']}",
                                         body.model_dump(), summ, r["coords"])
    return res


@app.get("/api/results")
def results() -> dict[str, Any]:
    p = ART / "results.json"
    if not p.exists():
        raise HTTPException(404, "Run `python -m evroute experiments` first.")
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- accounts
class SignupIn(BaseModel):
    email: str = Field(..., max_length=254)
    password: str = Field(..., min_length=8, max_length=200)
    name: str = Field("", max_length=120)
    org_name: str | None = Field(None, max_length=120)
    plan: Literal["free", "pro", "fleet"] = "free"
    region: Region = "eu"
    locale: str = Field("en", max_length=5)
    accept_terms: bool = False


class LoginIn(BaseModel):
    email: str
    password: str


@app.post("/api/auth/signup")
def signup(body: SignupIn) -> dict:
    if not body.accept_terms:
        raise HTTPException(400, "please accept the terms and privacy policy")
    try:
        store.create_user(body.email, body.password, body.name, body.org_name, body.plan, body.region, body.locale)
        token, user = store.login(body.email, body.password)
    except store.AuthError as e:
        raise HTTPException(400, str(e))
    METRICS["signups"] += 1
    return {"token": token, "user": user}


@app.post("/api/auth/login")
def login(body: LoginIn) -> dict:
    try:
        token, user = store.login(body.email, body.password)
    except store.AuthError as e:
        raise HTTPException(401, str(e))
    return {"token": token, "user": user}


@app.post("/api/auth/logout")
def logout(authorization: str | None = Header(None)) -> dict:
    if authorization and authorization.lower().startswith("bearer "):
        store.logout(authorization[7:].strip())
    return {"ok": True}


@app.get("/api/me")
def me(p: dict = Depends(require_user)) -> dict:
    u = store.get_user(p["user_id"]) if p.get("user_id") else None
    return {"user": u, "plan": p["plan"], "limits": store.PLANS[p["plan"]]}


class PlanChange(BaseModel):
    plan: Literal["free", "pro", "fleet", "enterprise"]


@app.post("/api/me/plan")
def change_plan(body: PlanChange, p: dict = Depends(require_user)) -> dict:
    """Demo upgrade. In production this is called by the payment provider's webhook (e.g. Stripe), never by the client."""
    if os.getenv("EVROUTE_DEMO_BILLING", "1") != "1":
        raise HTTPException(403, "plan changes are handled by billing")
    store.set_plan(p["org_id"], body.plan)
    return {"ok": True, "plan": body.plan}


@app.get("/api/me/export")
def export_me(p: dict = Depends(require_user)) -> JSONResponse:
    """GDPR Art. 15/20: download all personal data."""
    return JSONResponse(store.export_user(p["user_id"]),
                        headers={"Content-Disposition": "attachment; filename=evroute-my-data.json"})


@app.delete("/api/me")
def delete_me(p: dict = Depends(require_user)) -> dict:
    """GDPR Art. 17: erase the account and its data."""
    store.delete_user(p["user_id"])
    return {"ok": True, "deleted": True}


# ---------------------------------------------------------------- API keys
class KeyIn(BaseModel):
    name: str = Field("default", max_length=60)


@app.post("/api/keys")
def new_key(body: KeyIn, p: dict = Depends(require_user)) -> dict:
    if not store.PLANS[p["plan"]]["api"]:
        raise HTTPException(403, "API keys need the Fleet or Enterprise plan")
    return store.create_api_key(p["org_id"], p.get("user_id"), body.name)


@app.get("/api/keys")
def keys(p: dict = Depends(require_user)) -> list[dict]:
    return store.list_api_keys(p["org_id"])


@app.delete("/api/keys/{key_id}")
def revoke(key_id: int, p: dict = Depends(require_user)) -> dict:
    if not store.revoke_api_key(p["org_id"], key_id):
        raise HTTPException(404, "not found")
    return {"ok": True}


# ---------------------------------------------------------------- saved trips
@app.get("/api/trips")
def trips(p: dict = Depends(require_user)) -> list[dict]:
    return store.list_trips(p["org_id"], p.get("user_id") if p.get("via") == "session" else None)


@app.delete("/api/trips/{trip_id}")
def del_trip(trip_id: int, p: dict = Depends(require_user)) -> dict:
    if not store.delete_trip(p["org_id"], trip_id):
        raise HTTPException(404, "not found")
    return {"ok": True}


@app.get("/api/trips/{trip_id}/gpx")
def trip_gpx(trip_id: int, p: dict = Depends(require_user)) -> Response:
    t = store.get_trip(p["org_id"], trip_id)
    if not t:
        raise HTTPException(404, "not found")
    pts = "\n".join(f'    <trkpt lat="{la:.6f}" lon="{lo:.6f}"/>' for la, lo in (t["coords"] or []))
    gpx = (f'<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="EVRoute" '
           f'xmlns="http://www.topografix.com/GPX/1/1">\n  <trk><name>{t["title"]}</name><trkseg>\n{pts}\n  </trkseg></trk>\n</gpx>\n')
    return Response(gpx, media_type="application/gpx+xml",
                    headers={"Content-Disposition": f"attachment; filename=evroute-trip-{trip_id}.gpx"})


# ---------------------------------------------------------------- fleet (B2B)
class VehicleIn(BaseModel):
    label: str = Field(..., max_length=60)
    model: str
    region: Region = "eu"
    location: str = Field(..., max_length=120)
    soc: float = Field(0.9, ge=0.05, le=1.0)
    payload: float | None = Field(None, ge=0, le=1500)


class VehicleUpdate(BaseModel):
    location: str | None = None
    soc: float | None = Field(None, ge=0.0, le=1.0)
    payload: float | None = Field(None, ge=0, le=1500)
    status: Literal["idle", "on_job", "charging", "maintenance"] | None = None


class JobIn(BaseModel):
    ref: str = Field("", max_length=60)
    origin: str
    dest: str
    region: Region = "eu"
    ready_hour: float = Field(7, ge=0, lt=48)
    deadline_h: float | None = Field(None, ge=0, lt=96)
    payload: float | None = Field(None, ge=0, le=1500)


class DispatchIn(BaseModel):
    region: Region = "eu"
    scenario: Scenario = "current"
    alpha: float = Field(0.05, gt=0, lt=0.5)
    temp: float | None = Field(None, ge=-35, le=50)
    hour: float = Field(7, ge=0, lt=24)
    commit: bool = False


@app.get("/api/fleet/vehicles")
def fleet_vehicles(p: dict = Depends(require_fleet)) -> list[dict]:
    return store.list_vehicles(p["org_id"])


@app.post("/api/fleet/vehicles")
def fleet_add_vehicle(body: VehicleIn, p: dict = Depends(require_fleet)) -> dict:
    if body.model not in VEHICLES:
        raise HTTPException(400, "unknown vehicle model")
    if len(store.list_vehicles(p["org_id"])) >= store.PLANS[p["plan"]]["fleet_vehicles"]:
        raise HTTPException(403, "vehicle limit of your plan reached")
    return {"id": store.add_vehicle(p["org_id"], body.label, body.model, body.region, body.location, body.soc, body.payload)}


@app.patch("/api/fleet/vehicles/{vid}")
def fleet_update_vehicle(vid: int, body: VehicleUpdate, p: dict = Depends(require_fleet)) -> dict:
    if not store.update_vehicle(p["org_id"], vid, **body.model_dump()):
        raise HTTPException(404, "not found")
    return {"ok": True}


@app.delete("/api/fleet/vehicles/{vid}")
def fleet_del_vehicle(vid: int, p: dict = Depends(require_fleet)) -> dict:
    if not store.delete_vehicle(p["org_id"], vid):
        raise HTTPException(404, "not found")
    return {"ok": True}


@app.get("/api/fleet/jobs")
def fleet_jobs(p: dict = Depends(require_fleet)) -> list[dict]:
    return store.list_jobs(p["org_id"])


@app.post("/api/fleet/jobs")
def fleet_add_job(body: JobIn, p: dict = Depends(require_fleet)) -> dict:
    return {"id": store.add_job(p["org_id"], body.ref, body.origin, body.dest, body.region, body.ready_hour,
                                body.deadline_h, body.payload)}


@app.delete("/api/fleet/jobs/{jid}")
def fleet_del_job(jid: int, p: dict = Depends(require_fleet)) -> dict:
    if not store.delete_job(p["org_id"], jid):
        raise HTTPException(404, "not found")
    return {"ok": True}


@app.post("/api/fleet/dispatch")
def fleet_dispatch(body: DispatchIn, p: dict = Depends(require_fleet)) -> dict:
    vs = [v for v in store.list_vehicles(p["org_id"]) if v["status"] == "idle" and v["region"] == body.region]
    js = [j for j in store.list_jobs(p["org_id"], "open") if j["region"] == body.region]
    if len(vs) * len(js) > 400:
        raise HTTPException(400, "batch too large for synchronous dispatch (max 20×20) — split it or use the batch API")
    ok, _ = store.consume_quota(p["org_id"], p["plan"], max(1, len(vs) * len(js)))
    if not ok:
        raise HTTPException(429, "daily planning quota reached")
    r = dispatch(vs, js, body.region, body.scenario, body.alpha, body.temp, body.hour)
    if body.commit:
        for a in r["assignments"]:
            store.assign_job(p["org_id"], a["job_id"], a["vehicle_id"], {k: a[k] for k in ("start_h", "finish_h", "late_h",
                                                                                            "deadhead_km", "risk_pct")}, "assigned")
            store.update_vehicle(p["org_id"], a["vehicle_id"], status="on_job")
    METRICS["dispatches"] += 1
    return r


@app.get("/api/fleet/summary")
def fleet_summary(p: dict = Depends(require_fleet)) -> dict:
    vs, js = store.list_vehicles(p["org_id"]), store.list_jobs(p["org_id"])
    by = defaultdict(int)
    for v in vs:
        by[v["status"]] += 1
    return {"vehicles": len(vs), "by_status": by, "avg_soc": (sum(v["soc"] for v in vs) / len(vs)) if vs else None,
            "low_soc": [v["label"] for v in vs if v["soc"] < 0.25],
            "jobs_open": sum(j["status"] == "open" for j in js), "jobs_assigned": sum(j["status"] == "assigned" for j in js)}


@app.post("/api/fleet/demo")
def fleet_demo(p: dict = Depends(require_fleet)) -> dict:
    """Load a sample European delivery fleet (5 vans/cars, 5 jobs) to try dispatch."""
    org = p["org_id"]
    for lab, m, loc, soc in (("Van NL-01", "etransit", "Rotterdam", 0.85), ("Van NL-02", "esprinter", "Amsterdam", 0.7),
                             ("Van DE-01", "etransit", "Cologne", 0.9), ("Car DE-02", "idthree", "Frankfurt", 0.8),
                             ("Van BE-01", "esprinter", "Brussels", 0.95)):
        store.add_vehicle(org, lab, m, "eu", loc, soc, None)
    for ref, a, b, ready, dl in (("PO-1001", "Amsterdam", "Hamburg", 7, 15), ("PO-1002", "Rotterdam", "Paris", 8, 17),
                                 ("PO-1003", "Cologne", "Munich", 7, 18), ("PO-1004", "Brussels", "Luxembourg", 9, 14),
                                 ("PO-1005", "Frankfurt", "Stuttgart", 8, 12)):
        store.add_job(org, ref, a, b, "eu", ready, dl, None)
    return {"ok": True}


# ---------------------------------------------------------------- static web app
(PAPER / "figures").mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=PAPER / "figures"), name="figures")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/sw.js")
def service_worker() -> FileResponse:
    return FileResponse(STATIC / "sw.js", media_type="application/javascript")


@app.get("/manifest.webmanifest")
def manifest() -> FileResponse:
    return FileResponse(STATIC / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
