"""CLI
  python -m evroute experiments          run every experiment → artifacts/, paper/figures, paper/results_macros.tex
  python -m evroute train                train the production energy model only (~20 s)
  python -m evroute plan Delhi Mumbai --vehicle nexon --soc 0.9 --temp 34 --hour 7 --alpha 0.05
  python -m evroute serve [--port 8000]  web app with interactive map
"""
from __future__ import annotations

import argparse


def main(argv=None):
    ap = argparse.ArgumentParser(prog="evroute")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("experiments"); e.add_argument("--quick", action="store_true")
    sub.add_parser("train")
    p = sub.add_parser("plan")
    p.add_argument("origin"); p.add_argument("dest")
    p.add_argument("--vehicle", default="nexon"); p.add_argument("--soc", type=float, default=0.9)
    p.add_argument("--temp", type=float, default=32); p.add_argument("--hour", type=float, default=7)
    p.add_argument("--alpha", type=float, default=0.05)
    s = sub.add_parser("serve"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    if a.cmd == "experiments":
        from .pipeline import run_all

        run_all(n_trips=2500, n_od=20, n_sim=20) if a.quick else run_all()
    elif a.cmd == "train":
        from .pipeline import train_production_model

        train_production_model()
    elif a.cmd == "plan":
        from .network import build_network
        from .pipeline import load_production_model
        from .planner import EnergyOracle, plan_route
        from .vehicles import VEHICLES

        net = build_network()
        model, conf = load_production_model()
        o = EnergyOracle(net, model, VEHICLES[a.vehicle], a.temp)
        p = plan_route(net, o, net.city(a.origin), net.city(a.dest), a.soc, a.hour, q=conf.factor(a.alpha, VEHICLES[a.vehicle].kind))
        if not p.feasible:
            print(f"No route keeps the {int(a.alpha * 100)} % risk guarantee — try a higher alpha or a larger battery.")
            return
        print(f"{a.origin} → {a.dest}: {p.km:.0f} km, {p.total_h:.1f} h "
              f"(drive {p.drive_h:.1f}, wait {p.wait_h:.1f}, charge {p.charge_h:.1f}), ₹{p.cost_rs:,.0f}, arrive {100 * p.arrive_soc:.0f} %")
        for s in p.stops:
            n = net.nodes[s.node]
            from .network import charge_point

            cp = charge_point(n, o.veh)
            kind = "15 A socket" if n.hub is None else f"{cp.power_kw:.0f} kW hub"
            print(f"  charge at {n.name} ({kind}): {100 * s.arrive_soc:.0f}% → {100 * s.target_soc:.0f}%, "
                  f"wait {60 * s.wait_h:.0f} min, charge {60 * s.charge_h:.0f} min, ₹{s.cost_rs:.0f}")
    else:
        import uvicorn

        uvicorn.run("evroute.api:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
