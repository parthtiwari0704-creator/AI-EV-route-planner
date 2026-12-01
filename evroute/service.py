"""Service layer shared by the web API, the CLI and the fleet dispatcher."""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np

from .network import Network, charge_point
from .planner import EnergyOracle, Plan, plan_naive, plan_route
from .vehicles import VEHICLES

DEFAULT_TEMP = {"in": 30.0, "eu": 8.0}


@lru_cache(maxsize=1)
def model_conf():
    from .pipeline import load_production_model

    return load_production_model()


@lru_cache(maxsize=4)
def network(region: str = "in", scenario: str = "current") -> Network:
    from .europe import build_region

    return build_region(region, scenario)


class PlanError(ValueError):
    pass


def resolve(net: Network, place: str) -> int:
    try:
        return net.city(place)
    except KeyError:
        pass
    parts = place.replace(" ", "").split(",")
    if len(parts) == 2:
        try:
            lat, lon = float(parts[0]), float(parts[1])
            return net.nearest_node(lat, lon, cities_only=True)
        except ValueError:
            pass
    raise PlanError(f"unknown place '{place}' — use a city from the list or 'lat,lon'")


def plan_json(net: Network, p: Plan, oracle: EnergyOracle, soc: float, hour: float, sims: int,
              adaptive_q: float | None = None, seed: int = 12345) -> dict:
    if not p.feasible or not p.segs:
        return {"method": p.method, "feasible": False}
    coords = [[net.nodes[net.segs[p.segs[0]].a].lat, net.nodes[net.segs[p.segs[0]].a].lon]] + \
             [[net.nodes[net.segs[s].b].lat, net.nodes[net.segs[s].b].lon] for s in p.segs]
    out = {"method": p.method, "feasible": True, "km": p.km, "total_h": p.total_h, "drive_h": p.drive_h,
           "wait_h": p.wait_h, "charge_h": p.charge_h, "cost": p.cost_rs, "cost_rs": p.cost_rs,
           "arrive_soc": p.arrive_soc, "q": p.q, "coords": coords, "soc_profile": p.soc_profile,
           "kwh_per_100km": None,
           "stops": [{"name": net.nodes[s.node].name, "lat": net.nodes[s.node].lat, "lon": net.nodes[s.node].lon,
                      "kw": charge_point(net.nodes[s.node], oracle.veh).power_kw,
                      "ports": charge_point(net.nodes[s.node], oracle.veh).ports,
                      "socket": net.nodes[s.node].hub is None, "arrive_soc": s.arrive_soc, "target_soc": s.target_soc,
                      "wait_min": 60 * s.wait_h, "charge_min": 60 * s.charge_h, "cost": s.cost_rs, "cost_rs": s.cost_rs,
                      "eta_h": s.arrive_hour} for s in p.stops]}
    e = sum(oracle.energy(si, hour) for si in p.segs)
    out["kwh_per_100km"] = 100 * e / max(p.km, 1e-6)
    if sims:
        from .evaluate import execute

        rng = np.random.default_rng(seed)
        runs = [execute(net, p, oracle, soc, hour, rng, adaptive=adaptive_q is not None, q=adaptive_q or 1.0)
                for _ in range(sims)]
        st = np.array([r["stranded"] for r in runs])
        ms = np.array([r["min_soc"] for r in runs])
        tt = np.array([r["time_h"] for r in runs if not r["stranded"]])
        out["sim"] = {"n": sims, "stranded_pct": 100 * float(st.mean()), "below_reserve_pct": 100 * float((ms < 0.1).mean()),
                      "time_p50": float(np.median(tt)) if len(tt) else None,
                      "time_p90": float(np.quantile(tt, 0.9)) if len(tt) else None,
                      "min_soc_p5": float(np.quantile(ms, 0.05))}
    return out


def plan_trip(origin: str, dest: str, vehicle: str = "idthree", region: str = "eu", scenario: str = "current",
              soc: float = 0.9, temp: float | None = None, hour: float = 8.0, alpha: float = 0.05,
              value_of_time: float | None = None, simulate: int = 200, payload: float | None = None,
              live: bool = False, compare: bool = True, stop_penalty_h: float = 0.3) -> dict:
    t0 = time.time()
    if vehicle not in VEHICLES:
        raise PlanError("unknown vehicle")
    veh = VEHICLES[vehicle]
    model, conf = model_conf()
    meta: dict = {"data_source": "offline network (synthetic charging hubs)"}
    net = None
    if live:
        from .live import LiveDataError, build_live_network, forecast_temp

        try:
            net, a, b, lm = build_live_network(origin, dest, region)
            src = " + ".join(f"{n} {k}" for k, n in lm.get("by_source", {}).items())
            meta = {"data_source": f"live: OSRM roads, {lm['chargers']} chargers along the route ({src}), Open-Meteo weather",
                    "live": lm}
            if temp is None:
                try:
                    temp = forecast_temp(*lm["midpoint"], hours_ahead=max(0.0, hour - time.localtime().tm_hour))["temp_c"]
                    meta["temp_source"] = "Open-Meteo forecast"
                except LiveDataError:
                    pass
        except LiveDataError as e:
            meta = {"data_source": "offline network (live data unavailable)", "live_error": str(e)}
            net = None
    if net is None:
        net = network(region, scenario)
        a, b = resolve(net, origin), resolve(net, dest)
    if a == b:
        raise PlanError("origin and destination are the same")
    if temp is None:
        temp = DEFAULT_TEMP[region]
        meta.setdefault("temp_source", "regional default")
    vot = net.region.value_of_time if value_of_time is None else value_of_time
    oracle = EnergyOracle(net, model, veh, temp, payload)
    q = conf.factor(alpha, veh.kind, temp)
    sp = stop_penalty_h
    risk = plan_route(net, oracle, a, b, soc, hour, q=q, value_of_time_rs=vot, method="risk_aware", stop_penalty_h=sp)
    res = {"alpha": alpha, "q": q, "temp": temp, "region": region, "scenario": net.scenario,
           "currency": net.region.currency, "symbol": net.region.symbol, "vehicle": veh.as_dict(),
           "origin": net.nodes[a].name, "dest": net.nodes[b].name, **meta,
           "risk_aware": plan_json(net, risk, oracle, soc, hour, simulate)}
    if compare:
        det = plan_route(net, oracle, a, b, soc, hour, q=1.0, value_of_time_rs=vot, method="deterministic", stop_penalty_h=sp)
        res["deterministic"] = plan_json(net, det, oracle, soc, hour, simulate)
        res["naive"] = plan_json(net, plan_naive(net, oracle, a, b, soc, hour, value_of_time_rs=vot), oracle, soc, hour,
                                 simulate)
    if not risk.feasible:
        for a2 in (0.1, 0.15, 0.2, 0.3, 0.4):
            if a2 <= alpha:
                continue
            p2 = plan_route(net, oracle, a, b, soc, hour, q=conf.factor(a2, veh.kind, temp), value_of_time_rs=vot,
                            stop_penalty_h=sp)
            if p2.feasible:
                res["suggested_alpha"] = a2
                break
        if region == "eu" and scenario == "current" and not live:
            res["afir_hint"] = True
    elif simulate:
        res["risk_aware_adaptive"] = plan_json(net, risk, oracle, soc, hour, simulate, adaptive_q=q)
        res["risk_aware_adaptive"]["method"] = "risk_aware+online"
    res["vehicle_kind"] = veh.kind
    res["compute_s"] = round(time.time() - t0, 2)
    return res


# ---------------------------------------------------------------- fleet dispatch
def dispatch(vehicles: list[dict], jobs: list[dict], region: str = "eu", scenario: str = "current", alpha: float = 0.05,
             temp: float | None = None, hour: float = 7.0, simulate: int = 60, lateness_weight: float = 3.0) -> dict:
    """Assign open jobs to idle vehicles (one job per vehicle) minimising total hours: deadhead to the
    pick-up + risk-calibrated job trip + lateness penalty. Pairs without a safe plan are infeasible.
    Solved exactly with the Hungarian algorithm (scipy.optimize.linear_sum_assignment)."""
    from scipy.optimize import linear_sum_assignment

    from .network import haversine_km

    t0 = time.time()
    net = network(region, scenario)
    model, conf = model_conf()
    temp = DEFAULT_TEMP[region] if temp is None else temp
    BIG = 1e6
    V, J = len(vehicles), len(jobs)
    if V == 0 or J == 0:
        return {"assignments": [], "unassigned_jobs": [j["id"] for j in jobs], "idle_vehicles": [v["id"] for v in vehicles]}
    cost = np.full((V, J), BIG)
    detail: dict = {}
    oracles: dict = {}
    for i, v in enumerate(vehicles):
        veh = VEHICLES[v["model"]]
        q = conf.factor(alpha, veh.kind, temp)
        key = (v["model"], v.get("payload"))
        if key not in oracles:
            oracles[key] = EnergyOracle(net, model, veh, temp, v.get("payload"))
        o = oracles[key]
        try:
            loc = resolve(net, v["location"])
        except PlanError:
            continue
        for j, job in enumerate(jobs):
            try:
                ja, jb = resolve(net, job["origin"]), resolve(net, job["dest"])
            except PlanError:
                continue
            na, nj = net.nodes[loc], net.nodes[ja]
            if haversine_km(na.lat, na.lon, nj.lat, nj.lon) > 900:   # cheap pruning
                continue
            soc, dh_h, dh = v["soc"], 0.0, None
            start = max(hour, job.get("ready_hour", hour))
            if loc != ja:
                dh = plan_route(net, o, loc, ja, soc, hour, q=q, max_labels=6, stop_penalty_h=0.3)
                if not dh.feasible:
                    continue
                dh_h = dh.total_h
                soc = max(0.2, dh.arrive_soc)
                start = max(hour + dh_h, job.get("ready_hour", hour))
            p = plan_route(net, o, ja, jb, soc, start % 24, q=q, max_labels=6, stop_penalty_h=0.3)
            if not p.feasible:
                continue
            finish = start + p.total_h
            late = max(0.0, finish - job["deadline_h"]) if job.get("deadline_h") else 0.0
            cost[i, j] = dh_h + p.total_h + lateness_weight * late + (start - hour - dh_h)  # idle waiting counts too
            detail[(i, j)] = (dh, p, start, finish, late, soc, o)
    rows, cols = linear_sum_assignment(cost)
    out, used_j, used_v = [], set(), set()
    for i, j in zip(rows, cols):
        if cost[i, j] >= BIG:
            continue
        dh, p, start, finish, late, soc_start, o = detail[(i, j)]
        pj = plan_json(net, p, o, soc_start, start % 24, simulate)
        out.append({"vehicle_id": vehicles[i]["id"], "vehicle": vehicles[i]["label"], "job_id": jobs[j]["id"],
                    "job": jobs[j].get("ref") or f"{jobs[j]['origin']}→{jobs[j]['dest']}",
                    "deadhead_h": dh.total_h if dh else 0.0, "deadhead_km": dh.km if dh else 0.0,
                    "start_h": start, "finish_h": finish, "late_h": late, "plan": pj,
                    "risk_pct": pj.get("sim", {}).get("stranded_pct")})
        used_j.add(j)
        used_v.add(i)
    feas = cost < BIG
    return {"assignments": out, "unassigned_jobs": [jobs[j]["id"] for j in range(J) if j not in used_j],
            "idle_vehicles": [vehicles[i]["id"] for i in range(V) if i not in used_v],
            "feasible_pairs": int(feas.sum()), "pairs": V * J, "alpha": alpha, "temp": temp,
            "total_hours": float(sum(a["finish_h"] - hour for a in out)), "compute_s": round(time.time() - t0, 2),
            "currency": net.region.currency}
