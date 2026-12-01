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


def train_production_model(n_trips: int = 6000, seed: int = 0, log=print):
    net = build_network()
    df = generate_dataset(net, n_trips, seed)
    tr, cal, te = split_trips(df, seed)
    import pandas as pd

    model = Hybrid().fit(pd.concat([tr, te]))
    conf = Conformal(model).calibrate(cal)
    ART.mkdir(exist_ok=True)
    joblib.dump({"model": model, "conformal_ratios": conf.ratios, "by_kind": conf.by_kind}, ART / "energy_model.joblib", compress=3)
    log(f"Saved hybrid energy model ({len(df):,} segments, {df.trip.nunique():,} trips)")
    return net, df, model, conf


def load_production_model():
    p = ART / "energy_model.joblib"
    if not p.exists():
        train_production_model(log=lambda *a: None)
    d = joblib.load(p)
    conf = Conformal(d["model"])
    conf.ratios = d["conformal_ratios"]
    conf.by_kind = d.get("by_kind", {})
    return d["model"], conf


def run_all(n_trips: int = 6000, n_od: int = 60, n_sim: int = 50, figures: bool = True, log=print) -> dict:
    t0 = time.time()
    log("1/4 Generating trips and training the production model …")
    net, df, model, conf = train_production_model(n_trips, log=log)
    log("2/4 Energy-model study (in-distribution + 3 distribution shifts) …")
    es = energy_study(df)
    log("3/4 Planning study (Monte Carlo execution of plans) …")
    ps = planning_study(net, model, conf, n_od=n_od, n_sim=n_sim, log=log)
    log("    two-wheeler planning study (50–250 km trips, no expressways) …")
    from .vehicles import TWO_WHEELERS

    ps2 = planning_study(net, model, conf, n_od=max(10, n_od // 2), n_sim=n_sim, seed=2, vehicles=TWO_WHEELERS,
                         km_range=(50, 250), log=None)
    log("4/4 Coverage study and charger siting …")
    cs = coverage_study(net, model, conf)
    res = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "data": {"segments": int(len(df)), "trips": int(df.trip.nunique()), "nodes": len(net.nodes),
                    "hubs": sum(1 for n in net.nodes if n.hub), "network_km": round(sum(s.km for s in net.segs) / 2)},
           "energy": es, "planning": ps, "planning_2w": ps2, "coverage": cs,
           "conformal_factors": {k: {str(a): conf.factor(a, k) for a in (0.2, 0.1, 0.05, 0.01)} for k in ("car", "2w")}}
    clean = _clean(res)
    ART.mkdir(exist_ok=True)
    (ART / "results.json").write_text(json.dumps(clean, indent=1), encoding="utf-8")
    ps["_df"].to_csv(ART / "planning_runs.csv", index=False)
    if figures:
        from .figures import make_figures

        make_figures(clean, ps["_df"], net)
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
    lines = ["% AUTO-GENERATED by `python -m evroute experiments` — do not edit by hand"]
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
