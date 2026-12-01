"""Run every experiment, save models, results, figures and LaTeX macros for the paper.

    python -m evroute experiments          (~2 minutes)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np

from .energy_model import Conformal, Hybrid, split_trips
from .evaluate import coverage_study, energy_study, planning_study
from .network import build_network
from .simulator import generate_dataset

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
PAPER = ROOT / "paper"


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def make_datasets(n_in: int = 6000, n_eu: int = 10000, seed: int = 0):
    """Synthetic trips on both continents (trip ids are disjoint: India < 100000 ≤ Europe)."""
    from .europe import build_europe

    net_in, net_eu = build_network(), build_europe()
    df_in = generate_dataset(net_in, n_in, seed)
    df_eu = generate_dataset(net_eu, n_eu, seed + 1, trip_offset=100_000)
    return net_in, net_eu, df_in, df_eu


def train_production_model(n_in: int = 6000, n_eu: int = 10000, seed: int = 0, log=print, n_trips=None):
    """One physics-informed model for both markets, Mondrian-calibrated on held-out trips."""
    import pandas as pd

    if n_trips is not None:  # backwards compatible: scale both datasets
        n_in, n_eu = n_trips, int(n_trips * 5 / 3)
    net_in, net_eu, df_in, df_eu = make_datasets(n_in, n_eu, seed)
    parts = [split_trips(d, seed) for d in (df_in, df_eu)]
    tr = pd.concat([p[0] for p in parts] + [p[2] for p in parts])
    cal = pd.concat([p[1] for p in parts])
    model = Hybrid().fit(tr)
    conf = Conformal(model).calibrate(cal)
    ART.mkdir(exist_ok=True)
    joblib.dump({"model": model, "conformal": conf.state(), "conformal_ratios": conf.ratios, "by_kind": conf.by_kind},
                ART / "energy_model.joblib", compress=3)
    log(f"Saved hybrid energy model ({len(df_in) + len(df_eu):,} segments, "
        f"{df_in.trip.nunique() + df_eu.trip.nunique():,} trips in India and Europe)")
    return net_in, net_eu, df_in, df_eu, model, conf


def load_production_model():
    p = ART / "energy_model.joblib"
    if not p.exists():
        train_production_model(log=lambda *a: None)
    d = joblib.load(p)
    conf = Conformal(d["model"])
    if "conformal" in d:
        conf.load_state(d["conformal"])
    else:
        conf.ratios, conf.by_kind = d["conformal_ratios"], d.get("by_kind", {})
    return d["model"], conf


def run_all(n_in: int = 6000, n_eu: int = 10000, n_od: int = 60, n_sim: int = 50, eu_od: int = 40, eu_sim: int = 30,
            figures: bool = True, log=print, n_trips=None) -> dict:
    from . import study_eu
    from .vehicles import TWO_WHEELERS

    if n_trips is not None:
        n_in, n_eu = n_trips, int(n_trips * 5 / 3)
    t0 = time.time()
    log("1/7 Generating trips (India + Europe) and training the production model …")
    net, net_eu, df, df_eu, model, conf = train_production_model(n_in, n_eu, log=log)
    log("2/7 India: energy-model study (in-distribution + 3 distribution shifts) …")
    es = energy_study(df)
    log("3/7 India: planning study, cars and two-wheelers (Monte Carlo execution of plans) …")
    ps = planning_study(net, model, conf, n_od=n_od, n_sim=n_sim, log=log)
    ps2 = planning_study(net, model, conf, n_od=max(10, n_od // 2), n_sim=n_sim, seed=2, vehicles=TWO_WHEELERS,
                         km_range=(50, 250), log=None)
    log("4/7 India: coverage study and charger siting …")
    cs = coverage_study(net, model, conf)
    log("5/7 Europe: energy shifts, Mondrian calibration, India → Europe transfer …")
    eu_energy = study_eu.energy_shifts(df_eu, df)
    eu_conf = study_eu.conformal_study(df_eu, df)
    log("6/7 Europe: planning matrix {current, AFIR} × {winter, summer} …")
    eu_plan = study_eu.planning_matrix(model, conf, n_od=eu_od, n_sim=eu_sim, log=log)
    log("7/7 Europe: coverage, per-country connectivity and charger siting …")
    eu_cov = study_eu.coverage_matrix(model, conf, log=log)
    from .europe import build_europe

    res = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "data": {"segments": int(len(df)), "trips": int(df.trip.nunique()), "nodes": len(net.nodes),
                    "hubs": sum(1 for n in net.nodes if n.hub), "network_km": round(sum(s.km for s in net.segs) / 2)},
           "energy": es, "planning": ps, "planning_2w": ps2, "coverage": cs,
           "conformal_factors": {k: {str(a): conf.factor(a, k) for a in (0.2, 0.1, 0.05, 0.01)} for k in ("car", "2w", "van")},
           "europe": {"data": {"segments": int(len(df_eu)), "trips": int(df_eu.trip.nunique()),
                               "current": study_eu.network_stats(net_eu),
                               "afir": study_eu.network_stats(build_europe(scenario="afir"))},
                      "energy": eu_energy, "conformal": eu_conf, "planning": eu_plan, "coverage": eu_cov}}
    clean = _clean(res)
    ART.mkdir(exist_ok=True)
    (ART / "results.json").write_text(json.dumps(clean, indent=1), encoding="utf-8")
    ps["_df"].to_csv(ART / "planning_runs.csv", index=False)
    eu_plan["current_winter"]["_df"].to_csv(ART / "planning_runs_eu_winter.csv", index=False)
    if figures:
        from .figures import make_figures

        make_figures(clean, ps["_df"], net)
        try:
            from .figures_eu import make_eu_figures

            make_eu_figures(clean, net_eu)
        except ImportError:
            pass
    write_latex_macros(clean)
    log(f"Done in {time.time() - t0:.0f} s → artifacts/ and paper/")
    return clean


AW = {"0.2": "Twenty", "0.1": "Ten", "0.05": "Five", "0.01": "One", "median": "Median"}


def write_latex_macros(r: dict) -> None:
    """Every number quoted in the paper comes from here, so text and results never diverge."""
    E, P, C = r["energy"], r["planning"]["summary"], r["coverage"]
    m = {}
    for k in ("legacy_rf", "physics", "gbm", "hybrid"):
        key = k.replace("_", "")
        m[f"tripMape{key}"] = E["in_distribution"][k]["trip_mape"]
        for sh in ("unseen_terrain", "unseen_heat", "unseen_vehicle"):
            m[f"{sh.replace('_', '')}Bias{key}"] = E[sh][k]["trip_bias"]
            m[f"{sh.replace('_', '')}Mape{key}"] = E[sh][k]["trip_mape"]
    for a, v in E.get("conformal_by_kind", {}).get("2w", {}).items():
        m[f"twcovPooled{AW[a]}"] = 100 * v["pooled_coverage"]
        m[f"twcovMondrian{AW[a]}"] = 100 * v["mondrian_coverage"]
    for a, v in E.get("conformal_by_kind", {}).get("car", {}).items():
        m[f"carcovMondrian{AW[a]}"] = 100 * v["mondrian_coverage"]
    for a, v in E["conformal"].items():
        m[f"cov{AW[a]}"] = 100 * v["coverage"]
        m[f"q{AW[a]}"] = v["factor"]
    names = {"naive": "naive", "deterministic": "det", "risk_0.2": "riskA", "risk_0.1": "riskB",
             "risk_0.05": "riskC", "risk_0.2+adaptive": "adapt"}
    for k, short in names.items():
        for f in ("stranding_pct", "mean_time_h", "mean_cost_rs", "mean_stops", "plan_success", "reserve_violation_pct",
                  "time_vs_deterministic_pct"):
            m[f"{short}{f.replace('_', '').replace('pct', 'Pct')}"] = P[k][f] * (100 if f == "plan_success" else 1)
    P2 = r["planning_2w"]["summary"]
    for k, short in names.items():
        for f in ("stranding_pct", "mean_time_h", "plan_success", "reserve_violation_pct", "time_vs_deterministic_pct"):
            m[f"tw{short}{f.replace('_', '').replace('pct', 'Pct')}"] = P2[k][f] * (100 if f == "plan_success" else 1)
    m["twnOD"] = r["planning_2w"]["n_od"]; m["twnCommonOD"] = r["planning_2w"]["n_common_od"]
    m["nOD"] = r["planning"]["n_od"]; m["nCommonOD"] = r["planning"]["n_common_od"]; m["nSim"] = r["planning"]["n_sim"]
    for row in C["table"]:
        m[f"cov{row['vehicle']}{AW[str(row['alpha'])]}"] = 100 * row["coverage"]
    for vk, tr in C["siting"].items():
        m[f"siting{vk}Before"] = 100 * tr[0]["coverage"]
        m[f"siting{vk}After"] = 100 * tr[-1]["coverage"]
        m[f"siting{vk}N"] = len(tr) - 1
    for k, v in r["data"].items():
        m[f"data{k.replace('_', '')}"] = v
    if "europe" in r:
        m.update(europe_macros(r["europe"], names))
    lines = ["% AUTO-GENERATED by `python -m evroute experiments` — do not edit by hand"]
    m = {k: (round(v, 2) if isinstance(v, float) and abs(v) < 1 and k.endswith("Abs") else v) for k, v in m.items()}
    for k, v in m.items():
        name = k
        assert name.isalpha(), name  # LaTeX macro names must be letters only
        if isinstance(v, float):
            s = f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"
        else:
            s = f"{v:,}" if isinstance(v, int) else str(v)
        lines.append(f"\\newcommand{{\\{name}}}{{{s}}}")
    PAPER.mkdir(exist_ok=True)
    (PAPER / "results_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


NUMW = {0: "Zero", 25: "TwentyFive", 50: "Fifty", 100: "Hundred", 200: "TwoHundred", 400: "FourHundred"}
SCEN = {"current_winter": "EuCW", "current_summer": "EuCS", "afir_winter": "EuAW", "afir_summer": "EuAS",
        "current_winter_classonly": "EuCWcls"}


def europe_macros(E: dict, names: dict) -> dict:
    """LaTeX macros for the European case study (letters-only names)."""
    m = {}
    d = E["data"]
    m["euSegments"], m["euTrips"] = d["segments"], d["trips"]
    for sc in ("current", "afir"):
        t = "Cur" if sc == "current" else "Afir"
        for k in ("cities", "nodes", "hubs", "countries", "network_km", "hubs_150kw"):
            m[f"eu{t}{k.replace('_', '').replace('150', 'Hpc')}"] = d[sc][k]
    for key, pre in SCEN.items():
        P = E["planning"][key]["summary"]
        m[f"{pre}nCommon"] = E["planning"][key]["n_common_od"]
        for meth, short in names.items():
            for f in ("stranding_pct", "mean_time_h", "plan_success", "reserve_violation_pct", "time_vs_deterministic_pct"):
                m[f"{pre}{short}{f.replace('_', '').replace('pct', 'Pct')}"] = P[meth][f] * (100 if f == "plan_success" else 1)
    m["euNOD"] = E["planning"]["current_winter"]["n_od"]
    m["euNSim"] = E["planning"]["current_winter"]["n_sim"]
    for shift in ("in_distribution", "unseen_cold", "unseen_alpine", "unseen_van", "india_to_europe", "india_to_europe_winter"):
        sh = "".join(w.capitalize() for w in shift.split("_"))
        for mod in ("legacy_rf", "physics", "gbm", "hybrid"):
            mm = mod.replace("_", "")
            m[f"eu{sh}Mape{mm}"] = E["energy"][shift][mod]["trip_mape"]
            m[f"eu{sh}Bias{mm}"] = E["energy"][shift][mod]["trip_bias"]
        m[f"eu{sh}N"] = E["energy"][shift]["n_test_trips"]
    C = E["conformal"]
    for a, w in (("0.1", "Ten"), ("0.05", "Five")):
        for meth, mn in (("pooled", "Pooled"), ("class", "Class"), ("class_band", "Band")):
            m[f"worst{mn}{w}"] = 100 * C["worst_group"][a][meth]
        for g, v in C["groups"].items():
            gk = g.replace("|", "").replace("2w", "tw").capitalize()
            for meth, mn in (("pooled", "Pooled"), ("class", "Class"), ("class_band", "Band")):
                m[f"grp{gk}{mn}{w}"] = 100 * v[a][meth]
            m[f"grp{gk}N"] = v["n"]
    for t in C["transfer"]:
        m[f"transfer{NUMW[t['n']]}"] = 100 * t["coverage"]
        m[f"transferPten{NUMW[t['n']]}"] = 100 * t["coverage_p10"]
        m[f"transferQ{NUMW[t['n']]}"] = t["mean_q"]
    m["indiaBiasOnEu"] = C["india_bias_on_eu_pct"]
    CV = E["coverage"]
    for row in CV["table"]:
        a = "Median" if str(row["alpha"]) == "median" else "Five"
        m[f"ecov{row['vehicle']}{'Cur' if row['scenario'] == 'current' else 'Afir'}{row['season'].capitalize()}{a}"] = 100 * row["coverage"]
    for k, cc in CV["countries"].items():
        t = ("Cur" if k.startswith("current") else "Afir") + k.split("_")[1].capitalize()
        for c in ("RO", "BG", "GR", "RS", "DE", "NL"):
            m[f"ctry{c.lower().capitalize()}{t}"] = 100 * cc[c]
    for vk, tr in CV["siting"].items():
        m[f"esiting{vk}Before"] = 100 * tr[0]["coverage"]
        m[f"esiting{vk}After"] = 100 * tr[-1]["coverage"]
        m[f"esiting{vk}N"] = len(tr) - 1
    return m
