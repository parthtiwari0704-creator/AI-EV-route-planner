"""Experiments.

1. Energy-model study (in-distribution + 3 distribution shifts, conformal coverage)
2. Planning study: plans from each method are EXECUTED many times in the stochastic simulator
   (hidden driver/wind/payload factors) → stranding probability, travel time, cost, stops
3. Coverage study ("charging deserts"): share of city pairs safely reachable per vehicle and risk
   level, and greedy siting of new charging hubs that most improves coverage
"""
from __future__ import annotations

import heapq
import itertools
import time

import numpy as np
import pandas as pd

from .energy_model import Conformal, Hybrid, evaluate_models, split_trips
from .network import Network, charge_point
from .physics import charge_time_h
from .planner import EnergyOracle, Plan, plan_naive, plan_route, shortest_path
from .queueing import STOP_OVERHEAD_H, expected_wait_h
from .simulator import TripContext, climate_temp, trip_zone, true_segment_energy
from .vehicles import VEHICLES


# ---------------------------------------------------------------- execution
def execute(net: Network, plan: Plan, oracle: EnergyOracle, soc_start: float, depart_hour: float, rng,
            adaptive: bool = False, q: float = 1.0, kappa: float = 3.0, reserve: float = 0.10) -> dict:
    """Drive the plan in the 'real world'. If adaptive, a safety layer learns the trip's consumption
    ratio online (shrinkage estimate) and tops up at any hub on the route when the next planned stop
    is no longer safely reachable."""
    veh = oracle.veh
    C = veh.battery_kwh
    ctx = TripContext.sample(rng, veh, oracle.temp, depart_hour)
    stops = {s.node: s for s in plan.stops}
    soc, t, cost, n_stops = soc_start, 0.0, 0.0, 0
    obs_true = obs_pred = 0.0
    min_soc = soc
    segs = plan.segs
    for k, si in enumerate(segs):
        node = net.segs[si].a
        hour = (depart_hour + t) % 24
        hub = charge_point(net.nodes[node], veh)
        target = stops[node].target_soc if node in stops else None
        if adaptive and hub is not None and k > 0:
            # predicted energy to the next planned stop (or destination)
            e_next, h2 = 0.0, hour
            for j in range(k, len(segs)):
                e_next += oracle.energy(segs[j], h2)
                h2 += oracle.drive_h(segs[j], h2)
                if net.segs[segs[j]].b in stops:
                    break
            # shrinkage estimate of this trip's true/predicted consumption ratio: the prior is
            # kappa pseudo-segments at ratio 1, so early on we trust the model, later the data
            prior = kappa * obs_pred / k
            r_hat = (obs_true + prior) / (obs_pred + prior)
            w = k / (k + kappa)
            margin = 1 + (q - 1) * (1 - w) + 0.06 * w   # conformal margin shrinks toward a small floor
            need = reserve + r_hat * margin * e_next / C
            if soc < need:
                target = max(target or 0.0, min(1.0, need + 0.03))
        if target is not None and hub is not None and soc < target - 1e-6:
            wait = expected_wait_h(hub, hour) + STOP_OVERHEAD_H
            ch = charge_time_h(max(soc, 0.0), target, hub.power_kw, veh, temp_c=ctx.temp_c)
            cost += (target - soc) * C / 0.93 * hub.price_rs_kwh * net.tod(hour + wait)
            t += wait + ch
            soc = target
            n_stops += 1
        e_true, dt = true_segment_energy(net, si, ctx, (depart_hour + t) % 24, rng)
        e_pred = oracle.energy(si, (depart_hour + t) % 24)
        obs_true += e_true; obs_pred += e_pred
        soc -= e_true / C
        t += dt
        min_soc = min(min_soc, soc)
        if soc <= 0:
            return {"stranded": True, "time_h": np.nan, "cost": cost, "stops": n_stops, "min_soc": soc, "km_done": k}
    return {"stranded": False, "time_h": t, "cost": cost, "stops": n_stops, "min_soc": min_soc, "arrive_soc": soc}


def _od_pairs(net, rng, n, lo=150, hi=1300):
    cities = [n_.id for n_ in net.nodes if n_.is_city]
    out = []
    tries = 0
    while len(out) < n and tries < 20 * n:
        tries += 1
        a, b = rng.choice(cities, 2, replace=False)
        sp = shortest_path(net, int(a), int(b))
        km = sum(net.segs[s].km for s in sp)
        if lo <= km <= hi:
            out.append((int(a), int(b), km))
    return out


def planning_study(net, model, conf: Conformal, n_od: int = 50, n_sim: int = 40, seed: int = 1,
                   vehicles=("nexon", "zsev", "atto"), alphas=(0.2, 0.1, 0.05), log=print,
                   km_range=(150, 1300), season: str = "any", od_list=None, conditional: bool = True,
                   common_excludes=()) -> dict:
    """`od_list` fixes the OD pairs (used to compare scenarios on identical trips);
    `conditional` uses the Mondrian (class × temperature-band) factor, else class-only."""
    rng = np.random.default_rng(seed)
    ods = od_list if od_list is not None else _od_pairs(net, rng, n_od, *km_range)
    rows = []
    t0 = time.time()
    reg = net.region.key
    for i, (a, b, km) in enumerate(ods):
        veh = VEHICLES[str(rng.choice(vehicles))]
        temp = climate_temp(rng, region=reg, zone=trip_zone(net, a), season=season)
        hour = float(rng.uniform(5, 10))
        soc0 = float(rng.uniform(0.75, 1.0))
        oracle = EnergyOracle(net, model, veh, temp)
        kind = veh.kind
        tq = temp if conditional else None
        plans = {"naive": plan_naive(net, oracle, a, b, soc0, hour),
                 "deterministic": plan_route(net, oracle, a, b, soc0, hour, q=1.0, method="deterministic")}
        for al in alphas:
            plans[f"risk_{al}"] = plan_route(net, oracle, a, b, soc0, hour, q=conf.factor(al, kind, tq), method=f"risk_{al}")
        plans["risk_0.2+adaptive"] = plans[f"risk_{alphas[0]}"]
        for name, p in plans.items():
            base = {"od": i, "origin": net.nodes[a].name, "dest": net.nodes[b].name, "km_sp": km, "veh": veh.key,
                    "temp": temp,
                    "method": name, "plan_ok": p.feasible and len(p.segs) > 0, "plan_h": p.total_h, "plan_stops": len(p.stops)}
            if not base["plan_ok"]:
                rows.append({**base, "sim": -1})
                continue
            adaptive = name.endswith("adaptive")
            q = conf.factor(alphas[0], kind, tq) if adaptive else 1.0
            srng = np.random.default_rng(10_000 * seed + i)  # SAME real-world draws for every method
            for s in range(n_sim):
                r = execute(net, p, oracle, soc0, hour, srng, adaptive=adaptive, q=q)
                rows.append({**base, "sim": s, **r})
        if log and (i + 1) % 10 == 0:
            log(f"  planning study {i + 1}/{len(ods)} OD pairs ({time.time() - t0:.0f} s)")
    df = pd.DataFrame(rows)
    sims = df[df.sim >= 0]
    # compare on OD pairs where EVERY method produced a plan
    ok_all = df[~df.method.isin(common_excludes)].groupby("od").plan_ok.all()
    common = sims[sims.od.isin(ok_all[ok_all].index)]
    summ = {}
    order = ["naive", "deterministic"] + [f"risk_{a}" for a in alphas] + ["risk_0.2+adaptive"]
    for m in order:
        d = common[common.method == m]
        dall = df[(df.method == m)].drop_duplicates("od")
        summ[m] = {"plan_success": float(dall.plan_ok.mean()), "stranding_pct": float(100 * d.stranded.mean()),
                   "mean_time_h": float(d.time_h.mean()), "mean_cost_rs": float(d.cost.mean()),
                   "plan_success_pct_all": float(100 * dall.plan_ok.mean()),
                   "mean_stops": float(d.stops.mean()), "p5_min_soc": float(np.nanpercentile(d.min_soc, 5)),
                   "reserve_violation_pct": float(100 * (d.min_soc < 0.10 - 1e-9).mean())}
    base_t = summ["deterministic"]["mean_time_h"]
    for m in summ:
        summ[m]["time_vs_deterministic_pct"] = 100 * (summ[m]["mean_time_h"] / base_t - 1)
    return {"summary": summ, "n_od": len(ods), "n_common_od": int(ok_all.sum()), "n_sim": n_sim, "_df": df}


# ---------------------------------------------------------------- coverage / charging deserts
def hub_graph_reach(net, oracle, q, reserve=0.10, hour=11.0, extra_hubs=()):
    """Connected components of the 'safely reachable on one full charge' hub graph."""
    C = oracle.veh.battery_kwh
    budget = (1.0 - reserve) * C / q
    hubs = [n.id for n in net.nodes if charge_point(n, oracle.veh) is not None] + list(extra_hubs)
    hubset = set(hubs)
    edges = {h: set() for h in hubs}
    for h in hubs:
        dist = {h: 0.0}
        pq = [(0.0, h)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, np.inf):
                continue
            if u != h and u in hubset:
                edges[h].add(u)
                continue
            for si in net.adj[u]:
                if not oracle.allowed(si):
                    continue
                s = net.segs[si]
                nd = d + oracle.energy(si, hour)
                if nd <= budget and nd < dist.get(s.b, np.inf):
                    dist[s.b] = nd
                    heapq.heappush(pq, (nd, s.b))
    comp, cid = {}, 0
    for h in hubs:
        if h in comp:
            continue
        stack = [h]; comp[h] = cid
        while stack:
            u = stack.pop()
            for v in edges[u]:
                if v not in comp and u in edges.get(v, ()):  # require both directions (round trips)
                    comp[v] = cid; stack.append(v)
        cid += 1
    return comp


def coverage(net, oracle, q, extra_hubs=()):
    comp = hub_graph_reach(net, oracle, q, extra_hubs=extra_hubs)
    cities = [n.id for n in net.nodes if n.is_city]
    pairs = list(itertools.combinations(cities, 2))
    ok = sum(1 for a, b in pairs if comp.get(a) is not None and comp.get(a) == comp.get(b))
    return ok / len(pairs)


def coverage_study(net, model, conf, vehicles=("ather", "olapro", "iqube", "tiago", "nexon", "zsev", "atto", "ioniq"),
                   alphas=(None, 0.2, 0.05, 0.01), temp=32.0, n_new_hubs: int = 5,
                   siting_vehicles=("nexon", "tiago", "ather")) -> dict:
    rows = []
    for v in vehicles:
        o = EnergyOracle(net, model, VEHICLES[v], temp)
        for a in alphas:
            q = 1.0 if a is None else conf.factor(a, VEHICLES[v].kind, temp)
            rows.append({"vehicle": v, "alpha": "median" if a is None else a, "coverage": coverage(net, o, q)})
    siting = {}
    for vk in siting_vehicles:
        o = EnergyOracle(net, model, VEHICLES[vk], temp)
        q = conf.factor(0.05, VEHICLES[vk].kind, temp)
        cand = [n.id for n in net.nodes if n.hub is None]
        chosen, base = [], coverage(net, o, q)
        trace = [{"added": None, "coverage": base}]
        for _ in range(n_new_hubs):
            best, best_c = None, base
            for c in cand:
                if c in chosen:
                    continue
                cv = coverage(net, o, q, extra_hubs=chosen + [c])
                if cv > best_c + 1e-12:
                    best, best_c = c, cv
            if best is None:
                break
            chosen.append(best); base = best_c
            trace.append({"added": net.nodes[best].name, "node": best, "lat": net.nodes[best].lat,
                          "lon": net.nodes[best].lon, "coverage": best_c})
        siting[vk] = trace
    trace = siting
    return {"table": rows, "siting": trace, "temp": temp}


def energy_study(df, seed=0):
    return evaluate_models(df, seed)
