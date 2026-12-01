"""CLI
  python -m evroute experiments          run every experiment → artifacts/, paper/figures, paper/results_macros.tex
  python -m evroute train                train the production energy model only (~20 s)
  python -m evroute plan Delhi Mumbai --vehicle nexon --soc 0.9 --temp 34 --hour 7 --alpha 0.05
  python -m evroute plan Amsterdam Munich --region eu --vehicle idthree --temp -3 [--scenario afir] [--live]
  python -m evroute serve [--port 8000]  web app with interactive map
"""
from __future__ import annotations

import argparse


def load_dotenv(path=".env"):
    """Read KEY=value lines from .env (inline '# comments' allowed) without overriding real env vars."""
    import os

    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.split(" #")[0].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if v.strip():
            os.environ.setdefault(k.strip(), v.strip())


def main(argv=None):
    load_dotenv()
    ap = argparse.ArgumentParser(prog="evroute")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("experiments"); e.add_argument("--quick", action="store_true")
    sub.add_parser("train")
    p = sub.add_parser("plan")
    p.add_argument("origin"); p.add_argument("dest")
    p.add_argument("--vehicle", default="nexon"); p.add_argument("--soc", type=float, default=0.9)
    p.add_argument("--temp", type=float, default=32); p.add_argument("--hour", type=float, default=7)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--region", choices=["in", "eu"], default="in"); p.add_argument("--scenario", choices=["current", "afir"], default="current")
    p.add_argument("--live", action="store_true", help="live roads/chargers/weather (needs EVROUTE_OCM_KEY)")
    s = sub.add_parser("serve"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    if a.cmd == "experiments":
        from .pipeline import run_all

        run_all(n_in=2500, n_eu=4000, n_od=20, n_sim=20, eu_od=12, eu_sim=15) if a.quick else run_all()
    elif a.cmd == "train":
        from .pipeline import train_production_model

        train_production_model()
    elif a.cmd == "plan":
        from .service import PlanError, plan_trip

        try:
            r = plan_trip(a.origin, a.dest, a.vehicle, a.region, a.scenario, a.soc, a.temp, a.hour, a.alpha,
                          simulate=200, live=a.live, compare=False)
        except PlanError as e:
            print(e)
            return
        p, sym = r["risk_aware"], r["symbol"]
        print(f"[{r['data_source']}] {r['temp']:.0f} °C")
        if not p["feasible"]:
            print(f"No route keeps the {int(a.alpha * 100)} % risk guarantee — try alpha {r.get('suggested_alpha', 'higher')}"
                  f"{', the AFIR network (--scenario afir)' if r.get('afir_hint') else ''} or a larger battery.")
            return
        print(f"{r['origin']} → {r['dest']}: {p['km']:.0f} km, {p['total_h']:.1f} h (drive {p['drive_h']:.1f}, wait {p['wait_h']:.1f}, "
              f"charge {p['charge_h']:.1f}), {sym}{p['cost']:,.0f}, arrive {100 * p['arrive_soc']:.0f} %, "
              f"stranded in {p['sim']['stranded_pct']:.1f} % of 200 simulated trips")
        for s_ in p["stops"]:
            kind = "15 A socket" if s_["socket"] else f"{s_['kw']:.0f} kW"
            print(f"  charge at {s_['name']} ({kind}): {100 * s_['arrive_soc']:.0f}% → {100 * s_['target_soc']:.0f}%, "
                  f"wait {s_['wait_min']:.0f} min, charge {s_['charge_min']:.0f} min, {sym}{s_['cost']:.2f}")
    else:
        import uvicorn

        uvicorn.run("evroute.api:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
