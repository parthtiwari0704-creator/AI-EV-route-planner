"""FastAPI backend: route planning, live Monte Carlo risk check, research results."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .network import build_network, charge_point
from .pipeline import ART, PAPER, load_production_model
from .planner import EnergyOracle, plan_naive, plan_route
from .vehicles import VEHICLES

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="EVRoute-India", version=__version__,
              description="Uncertainty-aware EV route and charging planner for Indian highways")


@lru_cache(maxsize=1)
def ctx():
    net = build_network()
    model, conf = load_production_model()
    return net, model, conf


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    net, _, conf = ctx()
    return {
        "cities": [{"name": n.name, "lat": n.lat, "lon": n.lon} for n in net.nodes if n.is_city],
        "hubs": [{"name": n.name, "lat": n.lat, "lon": n.lon, "kw": n.hub.power_kw, "ports": n.hub.ports,
                  "price": n.hub.price_rs_kwh, "city": n.is_city} for n in net.nodes if n.hub],
        "roads": [[[net.nodes[s.a].lat, net.nodes[s.a].lon], [net.nodes[s.b].lat, net.nodes[s.b].lon], s.road]
                  for s in net.segs[::2]],
        "vehicles": [{"key": v.key, "name": v.name, "kwh": v.battery_kwh, "dc_kw": v.max_dc_kw, "kind": v.kind}
                     for v in VEHICLES.values()],
        "conformal": {k: {str(a): conf.factor(a, k) for a in (0.2, 0.1, 0.05, 0.01)} for k in ("car", "2w")},
    }


class PlanIn(BaseModel):
    origin: str
    dest: str
    vehicle: str = "nexon"
    soc: float = Field(0.9, ge=0.15, le=1.0)
    temp: float = Field(32, ge=-5, le=50)
    hour: float = Field(7, ge=0, lt=24)
    alpha: float = Field(0.05, gt=0, lt=0.5)
    value_of_time: float = Field(300, ge=0, le=5000)
    simulate: int = Field(200, ge=0, le=1000)


def _plan_json(net, p, oracle, body: PlanIn, sims: int, adaptive_q: float | None = None):
    if not p.feasible or not p.segs:
        return {"method": p.method, "feasible": False}
    coords = [[net.nodes[net.segs[p.segs[0]].a].lat, net.nodes[net.segs[p.segs[0]].a].lon]] + \
             [[net.nodes[net.segs[s].b].lat, net.nodes[net.segs[s].b].lon] for s in p.segs]
    out = {"method": p.method, "feasible": True, "km": p.km, "total_h": p.total_h, "drive_h": p.drive_h,
           "wait_h": p.wait_h, "charge_h": p.charge_h, "cost_rs": p.cost_rs, "arrive_soc": p.arrive_soc,
           "q": p.q, "coords": coords, "soc_profile": p.soc_profile,
           "stops": [{"name": net.nodes[s.node].name, "lat": net.nodes[s.node].lat, "lon": net.nodes[s.node].lon,
                      "kw": charge_point(net.nodes[s.node], oracle.veh).power_kw,
                      "socket": net.nodes[s.node].hub is None, "arrive_soc": s.arrive_soc, "target_soc": s.target_soc,
                      "wait_min": 60 * s.wait_h, "charge_min": 60 * s.charge_h, "cost_rs": s.cost_rs} for s in p.stops]}
    if sims:
        from .evaluate import execute

        rng = np.random.default_rng(12345)
        runs = [execute(net, p, oracle, body.soc, body.hour, rng, adaptive=adaptive_q is not None,
                        q=adaptive_q or 1.0) for _ in range(sims)]
        st = np.array([r["stranded"] for r in runs])
        ms = np.array([r["min_soc"] for r in runs])
        tt = np.array([r["time_h"] for r in runs if not r["stranded"]])
        out["sim"] = {"n": sims, "stranded_pct": 100 * float(st.mean()), "below_reserve_pct": 100 * float((ms < 0.1).mean()),
                      "time_p50": float(np.median(tt)) if len(tt) else None, "time_p90": float(np.quantile(tt, 0.9)) if len(tt) else None,
                      "min_soc_p5": float(np.quantile(ms, 0.05))}
    return out


@app.post("/api/plan")
def plan(body: PlanIn) -> dict[str, Any]:
    net, model, conf = ctx()
    if body.vehicle not in VEHICLES:
        raise HTTPException(400, "unknown vehicle")
    try:
        a, b = net.city(body.origin), net.city(body.dest)
    except KeyError as e:
        raise HTTPException(400, f"unknown city {e}")
    if a == b:
        raise HTTPException(400, "origin and destination are the same")
    oracle = EnergyOracle(net, model, VEHICLES[body.vehicle], body.temp)
    kind = VEHICLES[body.vehicle].kind
    q = conf.factor(body.alpha, kind)
    risk = plan_route(net, oracle, a, b, body.soc, body.hour, q=q, value_of_time_rs=body.value_of_time, method="risk_aware")
    det = plan_route(net, oracle, a, b, body.soc, body.hour, q=1.0, value_of_time_rs=body.value_of_time, method="deterministic")
    naive = plan_naive(net, oracle, a, b, body.soc, body.hour)
    res = {"alpha": body.alpha, "q": q,
           "risk_aware": _plan_json(net, risk, oracle, body, body.simulate),
           "deterministic": _plan_json(net, det, oracle, body, body.simulate),
           "naive": _plan_json(net, naive, oracle, body, body.simulate)}
    if not risk.feasible:
        # find the smallest risk level that still gives a plan, so the user gets an actionable option
        for a2 in (0.1, 0.15, 0.2, 0.3, 0.4):
            if a2 <= body.alpha:
                continue
            p2 = plan_route(net, oracle, a, b, body.soc, body.hour, q=conf.factor(a2, kind), value_of_time_rs=body.value_of_time)
            if p2.feasible:
                res["suggested_alpha"] = a2
                break
        res["vehicle_kind"] = VEHICLES[body.vehicle].kind
    if risk.feasible and body.simulate:
        res["risk_aware_adaptive"] = _plan_json(net, risk, oracle, body, body.simulate, adaptive_q=q)
        res["risk_aware_adaptive"]["method"] = "risk_aware+online"
    return res


@app.get("/api/results")
def results() -> dict[str, Any]:
    p = ART / "results.json"
    if not p.exists():
        raise HTTPException(404, "Run `python -m evroute experiments` first.")
    return json.loads(p.read_text(encoding="utf-8"))


(PAPER / "figures").mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=PAPER / "figures"), name="figures")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
