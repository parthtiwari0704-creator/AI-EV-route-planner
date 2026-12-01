"""European case-study figures — written to paper/figures/."""
from __future__ import annotations

import numpy as np

from .figures import COL, LBL, _save, plt

LABEL_CITIES = ("London", "Paris", "Madrid", "Lisbon", "Rome", "Berlin", "Warsaw", "Vienna", "Stockholm", "Oslo",
                "Amsterdam", "Munich", "Milan", "Athens", "Bucharest", "Budapest", "Edinburgh", "Barcelona", "Belgrade",
                "Copenhagen", "Lyon", "Sofia", "Prague", "Zurich")


def _draw_eu(ax, net, title):
    for s in net.segs[::2]:
        a, b = net.nodes[s.a], net.nodes[s.b]
        ax.plot([a.lon, b.lon], [a.lat, b.lat], color="#8e44ad" if s.road == "shuttle" else "#c3cbd4",
                lw=1.2 if s.road == "shuttle" else 0.7, ls="--" if s.road == "shuttle" else "-", zorder=1)
    for lo, hi, c, lab in ((0, 149, "#9fd0b6", "< 150 kW"), (150, 299, "#2f8a57", "150–299 kW"), (300, 1e9, "#0b4f2f", "≥ 300 kW")):
        h = [n for n in net.nodes if n.hub and lo <= n.hub.power_kw <= hi]
        ax.scatter([n.lon for n in h], [n.lat for n in h], s=5, color=c, zorder=2, label=f"{lab} ({len(h)})")
    c = [n for n in net.nodes if n.is_city]
    ax.scatter([n.lon for n in c], [n.lat for n in c], s=10, color="#121820", zorder=3)
    for n in c:
        if n.name in LABEL_CITIES:
            ax.text(n.lon + 0.3, n.lat + 0.2, n.name, fontsize=6, clip_on=True)
    ax.set_aspect(1 / np.cos(np.radians(48)), adjustable="datalim")
    ax.set_title(title)
    ax.legend(fontsize=6, loc="lower right", markerscale=2)
    ax.set_xticks([]); ax.set_yticks([])


def make_eu_figures(r, net_eu=None):
    from .europe import build_europe

    EU = r["europe"]
    cur, afir = build_europe(scenario="current"), build_europe(scenario="afir")
    # 1 network: today vs AFIR
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.2))
    _draw_eu(axs[0], cur, "Today (stylised deployment tiers)")
    _draw_eu(axs[1], afir, "AFIR-2027 scenario (≥150 kW pool ≤ 60 km)")
    _save(fig, "fig_eu_network")

    # 2 seasons × scenarios: stranding and time
    P = EU["planning"]
    keys = [("current_summer", "today · summer"), ("current_winter", "today · winter"), ("afir_summer", "AFIR · summer"),
            ("afir_winter", "AFIR · winter")]
    meths = ["deterministic", "risk_0.2", "risk_0.05", "risk_0.2+adaptive"]
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.3))
    x = np.arange(len(keys)); w = 0.2
    for i, m in enumerate(meths):
        axs[0].bar(x + (i - 1.5) * w, [P[k]["summary"][m]["stranding_pct"] for k, _ in keys], w, color=COL[m], label=LBL[m])
        axs[1].bar(x + (i - 1.5) * w, [P[k]["summary"][m]["mean_time_h"] for k, _ in keys], w, color=COL[m])
    for a, t in zip(axs, ("Stranded trips (%)", "Mean door-to-door time (h)")):
        a.set_xticks(x); a.set_xticklabels([l for _, l in keys], fontsize=7.5); a.set_title(t)
    axs[0].set_ylim(0, 1.45 * max(P[k]["summary"]["deterministic"]["stranding_pct"] for k, _ in keys))
    axs[0].legend(fontsize=6.5, ncol=2, loc="upper center")
    _save(fig, "fig_eu_seasons")

    # 3 India → Europe calibration transfer
    T = EU["conformal"]["transfer"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    n = [t["n"] for t in T]
    xs = np.arange(len(n))
    ax.plot(xs, [100 * t["coverage"] for t in T], "o-", color=COL["hybrid"], label="mean coverage")
    ax.plot(xs, [100 * t["coverage_p10"] for t in T], "s--", color=COL["risk_0.2"], label="10th percentile over draws")
    ax.axhline(95, color="#b8322a", ls=":", lw=1); ax.text(0, 95.4, "target 95 %", fontsize=7, color="#b8322a")
    ax.set_xticks(xs); ax.set_xticklabels(n)
    ax.set(xlabel="European calibration trips (0 = India calibration only)", ylabel="coverage on European trips (%)",
           title="Few-shot recalibration, India → Europe")
    ax2 = ax.twinx()
    ax2.bar(xs, [t["mean_q"] for t in T], 0.35, color="#d9d9d9", alpha=0.6, zorder=0)
    ax2.set_ylabel("mean inflation factor q", fontsize=8)
    ax2.set_ylim(1, max(t["mean_q"] for t in T) * 1.6)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.legend(fontsize=7, loc="lower right")
    _save(fig, "fig_eu_transfer")

    # 4 per-country connectivity (winter, ID.3, α = 0.05)
    C = EU["coverage"]["countries"]
    ccs = sorted(C["current_winter"], key=lambda c: C["current_winter"][c])
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    x = np.arange(len(ccs)); w = 0.27
    for i, (k, lab, col) in enumerate((("current_summer", "today · summer", "#8fb3dc"), ("current_winter", "today · winter", "#1f5fa8"),
                                       ("afir_winter", "AFIR · winter", "#2f8a57"))):
        ax.bar(x + (i - 1) * w, [100 * C[k][c] for c in ccs], w, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(ccs, fontsize=7.5)
    ax.set(ylabel="safely connected city pairs (%)", title="Charging connectivity by country — VW ID.3, α = 0.05")
    ax.legend(fontsize=7, ncol=3)
    _save(fig, "fig_eu_countries")

    # 5 energy-model shifts
    E = EU["energy"]
    groups = ["in_distribution", "unseen_cold", "unseen_alpine", "unseen_van", "india_to_europe", "india_to_europe_winter"]
    gl = ["in-distr.", "unseen\ncold", "unseen\nalpine", "unseen\nvan", "India→\nEurope", "India→\nEU winter"]
    models = ["legacy_rf", "physics", "gbm", "hybrid"]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.2))
    x = np.arange(len(groups)); w = 0.2
    for i, m in enumerate(models):
        axs[0].bar(x + (i - 1.5) * w, [E[g][m]["trip_mape"] for g in groups], w, color=COL[m], label=LBL[m])
        axs[1].bar(x + (i - 1.5) * w, [abs(E[g][m]["trip_bias"]) for g in groups], w, color=COL[m])
    for a, t in zip(axs, ("Trip energy error (MAPE, %)", "Systematic bias |%|")):
        a.set_xticks(x); a.set_xticklabels(gl, fontsize=7); a.set_title(t)
    axs[0].legend(fontsize=7)
    _save(fig, "fig_eu_energy")

    # 6 coverage heat-map: vehicle × (scenario, season)
    tab = EU["coverage"]["table"]
    veh = list(dict.fromkeys(t["vehicle"] for t in tab))
    cols = [(sc, se) for sc in ("current", "afir") for se in ("summer", "winter")]
    M = np.array([[next(t["coverage"] for t in tab if t["vehicle"] == v and t["scenario"] == sc and t["season"] == se
                        and str(t["alpha"]) == "0.05") for sc, se in cols] for v in veh])
    from .vehicles import VEHICLES

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    im = ax.imshow(100 * M, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    for i in range(len(veh)):
        for j in range(len(cols)):
            ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"{'today' if a == 'current' else 'AFIR'}\n{b}" for a, b in cols], fontsize=7)
    ax.set_yticks(range(len(veh))); ax.set_yticklabels([VEHICLES[v].name for v in veh], fontsize=7)
    ax.set_title("Safely connected city pairs (%), α = 0.05")
    fig.colorbar(im, ax=ax, fraction=0.04)
    _save(fig, "fig_eu_coverage")
