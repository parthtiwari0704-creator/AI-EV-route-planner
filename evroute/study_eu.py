"""Pan-European case study and India → Europe transfer experiments.

E1  energy models on European trips, and four distribution shifts:
      unseen_cold       train on trips above +3 °C, test below −5 °C
      unseen_alpine     train without the most mountainous trips, test on them
      unseen_van        train without light commercial vans, test on vans
      india_to_europe   train on Indian trips only, test on all European trips (and on winter trips)
E2  conformal calibration on European test trips: pooled vs class-Mondrian vs class × temperature-
    band Mondrian coverage per group, and few-shot TRANSFER: a model calibrated in India is
    re-calibrated with n ∈ {0, 25, 50, 100, 200, 400} European trips
E3  planning: Monte Carlo execution on identical OD pairs for {current, AFIR} charging × {winter, summer}
E4  coverage (charging deserts) per vehicle, season and scenario; per-country connectivity; greedy siting
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd

from .energy_model import MODELS, Conformal, Hybrid, _metrics, split_trips, temp_band
from .europe import COUNTRY_NAMES, build_europe
from .evaluate import _od_pairs, coverage, coverage_study, hub_graph_reach, planning_study
from .planner import EnergyOracle
from .vehicles import EU_CARS, EU_VANS, VEHICLES

EU_PLAN_VEHICLES = ("zoe", "etwoohe", "idthree", "modelthree", "modely", "evsix", "enyaq", "etransit")
EU_COVER_VEHICLES = ("spring", "zoe", "etwoohe", "idthree", "modelthree", "evsix", "etransit", "esprinter", "cefour")
SEASON_TEMP = {"winter": -5.0, "summer": 22.0}


def _shift(df_train, df_test):
    out = {"n_test_trips": int(df_test.trip.nunique())}
    for k, C in MODELS.items():
        m = C().fit(df_train)
        out[k] = _metrics(df_test, m.predict(df_test))
    return out


def energy_shifts(df_eu: pd.DataFrame, df_in: pd.DataFrame, seed: int = 0) -> dict:
    tr, cal, te = split_trips(df_eu, seed)
    res = {"in_distribution": _shift(pd.concat([tr, cal]), te)}
    trip_t = df_eu.groupby("trip").true_temp.first()
    warm, cold = set(trip_t[trip_t > 3].index), set(trip_t[trip_t < -5].index)
    res["unseen_cold"] = _shift(df_eu[df_eu.trip.isin(warm)], df_eu[df_eu.trip.isin(cold)])
    rough = df_eu.assign(r=(df_eu.gain + df_eu.loss) / df_eu.km).groupby("trip").r.max()
    hilly = set(rough[rough > np.quantile(rough, 0.90)].index)
    res["unseen_alpine"] = _shift(df_eu[~df_eu.trip.isin(hilly)], df_eu[df_eu.trip.isin(hilly)])
    vans = set(df_eu.trip[df_eu.veh.isin(EU_VANS)])
    res["unseen_van"] = _shift(df_eu[~df_eu.trip.isin(vans)], df_eu[df_eu.trip.isin(vans)])
    res["india_to_europe"] = _shift(df_in, df_eu)
    res["india_to_europe_winter"] = _shift(df_in, df_eu[df_eu.trip.isin(set(trip_t[trip_t < 0].index))])
    return res


def conformal_study(df_eu: pd.DataFrame, df_in: pd.DataFrame, seed: int = 0, alphas=(0.1, 0.05),
                    n_shots=(0, 25, 50, 100, 200, 400), reps: int = 30) -> dict:
    tr_eu, cal_eu, te_eu = split_trips(df_eu, seed)
    tr_in, cal_in, _ = split_trips(df_in, seed)
    model = Hybrid().fit(pd.concat([tr_in, tr_eu]))
    g_cal = Conformal.trip_table(model, cal_eu)
    g_te = Conformal.trip_table(model, te_eu)
    cp = Conformal(model).calibrate_table(g_cal)
    groups = {}
    for (k, b), x in g_te.groupby(["kind", "band"]):
        if len(x) < 15:
            continue
        row = {"n": int(len(x))}
        for a in alphas:
            t = x.temp.iloc[0]
            row[str(a)] = {"pooled": float(np.mean(x.r <= cp.factor(a))),
                           "class": float(np.mean(x.r <= cp.factor(a, k))),
                           "class_band": float(np.mean(x.r <= cp.factor(a, k, t))),
                           "q_pooled": cp.factor(a), "q_class_band": cp.factor(a, k, t)}
        groups[f"{k}|{b}"] = row
    # worst-group coverage: the quantity a commercial SLA cares about
    worst = {}
    for a in alphas:
        for meth in ("pooled", "class", "class_band"):
            worst.setdefault(str(a), {})[meth] = min(v[str(a)][meth] for v in groups.values())

    # India → Europe transfer: India-only model, India calibration, then few-shot EU recalibration
    m_in = Hybrid().fit(tr_in)
    g_in = Conformal.trip_table(m_in, cal_in)
    g_eu_cal = Conformal.trip_table(m_in, cal_eu)
    g_eu_te = Conformal.trip_table(m_in, te_eu)
    rng = np.random.default_rng(seed)
    transfer = []
    for n in n_shots:
        covs, qs = [], []
        for _ in range(reps if n else 1):
            if n == 0:
                c = Conformal(m_in).calibrate_table(g_in)
            else:
                pick = g_eu_cal.sample(n=min(n, len(g_eu_cal)), random_state=int(rng.integers(1e9)))
                c = Conformal(m_in).calibrate_table(pick)
            q = np.array([c.factor(0.05, k, t) for k, t in zip(g_eu_te.kind, g_eu_te.temp)])
            covs.append(float(np.mean(g_eu_te.r <= q)))
            qs.append(float(np.mean(q)))
        transfer.append({"n": n, "coverage": float(np.mean(covs)), "coverage_p10": float(np.quantile(covs, 0.1)),
                         "mean_q": float(np.mean(qs))})
    return {"groups": groups, "worst_group": worst, "transfer": transfer,
            "india_bias_on_eu_pct": float(100 * (g_eu_te.p.sum() / g_eu_te.energy.sum() - 1))}


def planning_matrix(model, conf, n_od: int = 40, n_sim: int = 30, seed: int = 5, log=print) -> dict:
    nets = {sc: build_europe(scenario=sc) for sc in ("current", "afir")}
    rng = np.random.default_rng(seed)
    ods = _od_pairs(nets["current"], rng, n_od, 300, 1600)
    out = {}
    for sc, net in nets.items():
        for season in ("winter", "summer"):
            t0 = time.time()
            r = planning_study(net, model, conf, n_od=n_od, n_sim=n_sim, seed=seed, vehicles=EU_PLAN_VEHICLES,
                               season=season, od_list=ods, log=None, common_excludes=("naive",))
            out[f"{sc}_{season}"] = r
            if log:
                log(f"    planning {sc}/{season}: {time.time() - t0:.0f} s")
    # class-only vs class × band calibration in winter (same plans otherwise)
    r = planning_study(nets["current"], model, conf, n_od=n_od, n_sim=n_sim, seed=seed, vehicles=EU_PLAN_VEHICLES,
                       season="winter", od_list=ods, log=None, conditional=False,
                       common_excludes=("naive",))
    out["current_winter_classonly"] = r
    return out


def country_connectivity(net, oracle, q) -> dict:
    """Share of city pairs, per country, with a safe charging connection."""
    comp = hub_graph_reach(net, oracle, q)
    cities = [n.id for n in net.nodes if n.is_city]
    per = {}
    for a, b in itertools.combinations(cities, 2):
        ok = comp.get(a) is not None and comp.get(a) == comp.get(b)
        for c in {net.country[a], net.country[b]}:
            per.setdefault(c, []).append(ok)
    return {c: float(np.mean(v)) for c, v in sorted(per.items())}


def coverage_matrix(model, conf, log=print) -> dict:
    out = {"table": [], "countries": {}, "siting": {}}
    for sc in ("current", "afir"):
        net = build_europe(scenario=sc)
        for season, T in SEASON_TEMP.items():
            cs = coverage_study(net, model, conf, vehicles=EU_COVER_VEHICLES, alphas=(None, 0.05), temp=T,
                                siting_vehicles=())
            for row in cs["table"]:
                out["table"].append({**row, "scenario": sc, "season": season})
            o = EnergyOracle(net, model, VEHICLES["idthree"], T)
            out["countries"][f"{sc}_{season}"] = country_connectivity(net, o, conf.factor(0.05, "car", T))
        if log:
            log(f"    coverage {sc} done")
    net = build_europe(scenario="current")
    t0 = time.time()
    for vk in ("zoe",):
        cs = coverage_study(net, model, conf, vehicles=(), temp=SEASON_TEMP["winter"], n_new_hubs=6, siting_vehicles=(vk,))
        out["siting"][vk] = cs["siting"][vk]
    if log:
        log(f"    siting: {time.time() - t0:.0f} s")
    out["country_names"] = COUNTRY_NAMES
    return out


def network_stats(net) -> dict:
    from .europe import TIER

    hubs = [n for n in net.nodes if n.hub]
    return {"cities": sum(n.is_city for n in net.nodes), "nodes": len(net.nodes), "hubs": len(hubs),
            "countries": len(set(net.country.values())), "network_km": round(sum(s.km for s in net.segs) / 2),
            "hubs_150kw": sum(1 for n in hubs if n.hub.power_kw >= 150),
            "hubs_by_tier": {t: sum(1 for n in hubs if TIER[net.country[n.id]] == t) for t in (1, 2, 3, 4)}}
