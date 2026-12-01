"""Publication figures (PNG + PDF) for the paper — written to paper/figures/."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .pipeline import PAPER  # noqa: E402

FIG = PAPER / "figures"
COL = {"legacy_rf": "#9aa3ad", "physics": "#d9822b", "gbm": "#7a4fb5", "hybrid": "#1f5fa8",
       "naive": "#9aa3ad", "deterministic": "#d9822b", "risk_0.2": "#8fb3dc", "risk_0.1": "#4f86c6",
       "risk_0.05": "#1f5fa8", "risk_0.2+adaptive": "#2f8a57"}
LBL = {"legacy_rf": "Original RF", "physics": "Physics", "gbm": "Pure GBM", "hybrid": "Physics-informed (ours)",
       "naive": "Naive (shortest + greedy)", "deterministic": "Deterministic optimal", "risk_0.2": "Risk-aware α=0.2",
       "risk_0.1": "Risk-aware α=0.1", "risk_0.05": "Risk-aware α=0.05", "risk_0.2+adaptive": "Risk-aware α=0.2 + online (ours)"}
plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "font.family": "DejaVu Sans"})


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _draw_network(ax, net, hubs=True, lw=0.8):
    for s in net.segs[::2]:
        a, b = net.nodes[s.a], net.nodes[s.b]
        ax.plot([a.lon, b.lon], [a.lat, b.lat], color="#c3cbd4", lw=lw, zorder=1)
    if hubs:
        h = [n for n in net.nodes if n.hub and not n.is_city]
        ax.scatter([n.lon for n in h], [n.lat for n in h], s=6, color="#2f8a57", zorder=2, label="highway charging hub")
    c = [n for n in net.nodes if n.is_city]
    ax.scatter([n.lon for n in c], [n.lat for n in c], s=14, color="#121820", zorder=3)
    for n in c:
        if n.name in ("Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad", "Jaipur", "Ahmedabad", "Lucknow", "Pune",
                      "Nagpur", "Bhopal", "Udaipur", "Chandigarh", "Varanasi", "Indore"):
            ax.text(n.lon + 0.15, n.lat + 0.1, n.name, fontsize=7, clip_on=True)
    ax.set_aspect(1 / np.cos(np.radians(23)), adjustable="datalim")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")


def make_figures(r, runs, net):
    E, P, C = r["energy"], r["planning"]["summary"], r["coverage"]
    # 1 energy models: trip MAPE and bias under shift
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2))
    groups = ["in_distribution", "unseen_terrain", "unseen_heat", "unseen_vehicle"]
    gl = ["in-distribution", "unseen terrain", "unseen heat", "unseen vehicle"]
    models = ["legacy_rf", "physics", "gbm", "hybrid"]
    x = np.arange(len(groups)); w = 0.2
    for i, mname in enumerate(models):
        axs[0].bar(x + (i - 1.5) * w, [E[g][mname]["trip_mape"] for g in groups], w, color=COL[mname], label=LBL[mname])
        axs[1].bar(x + (i - 1.5) * w, [abs(E[g][mname]["trip_bias"]) for g in groups], w, color=COL[mname])
    for a, t in zip(axs, ("Trip energy error (MAPE, %)", "Systematic bias |%|")):
        a.set_xticks(x); a.set_xticklabels(gl, fontsize=8); a.set_title(t)
    axs[0].legend(fontsize=7, ncol=2)
    _save(fig, "fig_energy_models")

    # 2 conformal calibration
    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    cf = E["conformal"]
    tgt = [cf[a]["target"] for a in cf]; cov = [cf[a]["coverage"] for a in cf]
    ax.plot([0.75, 1], [0.75, 1], color="#bbb", ls="--", lw=1)
    ax.plot(tgt, cov, "o-", color=COL["hybrid"])
    for a in cf:
        ax.annotate(f"q={cf[a]['factor']:.2f}", (cf[a]["target"], cf[a]["coverage"]), xytext=(4, -10), textcoords="offset points", fontsize=7)
    ax.set(xlabel="target coverage 1−α", ylabel="empirical coverage (test trips)", title="Trip-level conformal calibration")
    _save(fig, "fig_conformal")

    # 3 risk / time trade-off
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for k, v in P.items():
        ax.scatter(v["mean_time_h"], v["stranding_pct"], s=70, color=COL[k], label=LBL[k], zorder=3, edgecolors="k", linewidths=0.5)
    ax.set(xlabel="mean door-to-door time (h)", ylabel="stranded (% of executions)", title="Safety vs. travel time")
    ax.set_yscale("symlog", linthresh=0.5)
    ax.legend(fontsize=6.8, loc="upper right")
    _save(fig, "fig_tradeoff")

    # 4 coverage heat-map
    rows = C["table"]
    vehs = list(dict.fromkeys(x["vehicle"] for x in rows)); al = list(dict.fromkeys(str(x["alpha"]) for x in rows))
    M = np.array([[next(x["coverage"] for x in rows if x["vehicle"] == v and str(x["alpha"]) == a) for a in al] for v in vehs])
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    im = ax.imshow(M * 100, cmap="RdYlGn", vmin=0, vmax=100)
    ax.set_xticks(range(len(al))); ax.set_xticklabels(["median" if a == "median" else f"α={a}" for a in al])
    ax.set_yticks(range(len(vehs))); ax.set_yticklabels(vehs)
    for i in range(len(vehs)):
        for j in range(len(al)):
            ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", fontsize=8)
    ax.set_title("City pairs safely reachable (%)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    _save(fig, "fig_coverage")

    # 5 network + siting
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    _draw_network(ax, net)
    marks = {"nexon": ("*", "#b8322a"), "tiago": ("P", "#d9822b"), "ather": ("D", "#7a4fb5")}
    for vk, tr in C["siting"].items():
        pts = [t for t in tr if t["added"]]
        if pts:
            ax.scatter([t["lon"] for t in pts], [t["lat"] for t in pts], s=150, marker=marks[vk][0], color=marks[vk][1],
                       zorder=5, edgecolors="k", label=f"proposed hub ({vk}: {100 * tr[0]['coverage']:.0f}%→{100 * tr[-1]['coverage']:.0f}%)")
    ax.legend(fontsize=7, loc="lower left"); ax.set_title("Network, charging hubs and proposed new hubs (α = 0.05)")
    _save(fig, "fig_network_siting")

    # 6 example plan: SOC profile, deterministic vs risk-aware
    from .pipeline import load_production_model
    from .planner import EnergyOracle, plan_route
    from .vehicles import VEHICLES

    model, conf = load_production_model()
    o = EnergyOracle(net, model, VEHICLES["nexon"], 34.0)
    a, b = net.city("Delhi"), net.city("Lucknow")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    for name, q, c in (("deterministic", 1.0, COL["deterministic"]), ("risk-aware α=0.05", conf.factor(0.05, "car"), COL["risk_0.05"])):
        p = plan_route(net, o, a, b, 0.9, 7, q=q)
        if not p.feasible:
            continue
        km = [x[0] for x in p.soc_profile]
        axs[0].plot(km, [100 * x[1] for x in p.soc_profile], color=c, lw=1.6, label=f"{name}: {p.total_h:.1f} h, {len(p.stops)} stops")
        axs[0].fill_between(km, [100 * x[2] for x in p.soc_profile], [100 * x[1] for x in p.soc_profile], color=c, alpha=0.15)
        lon = [net.nodes[net.segs[p.segs[0]].a].lon] + [net.nodes[net.segs[s].b].lon for s in p.segs]
        lat = [net.nodes[net.segs[p.segs[0]].a].lat] + [net.nodes[net.segs[s].b].lat for s in p.segs]
        if name.startswith("risk"):
            _draw_network(axs[1], net, hubs=False, lw=0.5)
            axs[1].plot(lon, lat, color=c, lw=2.2)
            axs[1].scatter([net.nodes[s.node].lon for s in p.stops], [net.nodes[s.node].lat for s in p.stops], s=40, color="#2f8a57", zorder=6, edgecolors="k")
            pad = 0.6
            axs[1].set_xlim(min(lon) - pad, max(lon) + pad); axs[1].set_ylim(min(lat) - pad, max(lat) + pad)
            axs[1].set_aspect(1 / np.cos(np.radians(np.mean(lat))), adjustable="box")
    axs[0].axhline(10, color="#b8322a", ls="--", lw=0.8); axs[0].text(5, 11, "reserve 10 %", fontsize=7, color="#b8322a")
    axs[0].set(xlabel="distance (km)", ylabel="SOC (%)", title="Delhi → Lucknow, Tata Nexon EV, 34 °C"); axs[0].legend(fontsize=7)
    axs[1].set_title("Risk-aware route and charging stops")
    _save(fig, "fig_example_plan")
