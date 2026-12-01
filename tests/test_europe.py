import numpy as np

from evroute.energy_model import Conformal, Physics, temp_band
from evroute.europe import EU_CITIES, build_europe
from evroute.physics import charge_time_h, nominal_energy_kwh
from evroute.planner import EnergyOracle, plan_route
from evroute.simulator import TripContext, true_segment_energy
from evroute.vehicles import VEHICLES


def test_cold_physics():
    hp, res = VEHICLES["idthree"], VEHICLES["zoe"]
    for v in (hp, res):
        warm = nominal_energy_kwh(v, 100, 100, 0, 0, 20, "motorway")
        cold = nominal_energy_kwh(v, 100, 100, 0, 0, -10, "motorway")
        assert 1.15 < cold / warm < 1.8, (v.key, cold / warm)
    # heat pump helps in the cold
    r_hp = nominal_energy_kwh(hp, 100, 100, 0, 0, -5, "motorway") / nominal_energy_kwh(hp, 100, 100, 0, 0, 20, "motorway")
    r_res = nominal_energy_kwh(res, 100, 100, 0, 0, -5, "motorway") / nominal_energy_kwh(res, 100, 100, 0, 0, 20, "motorway")
    assert r_hp < r_res
    # cold DC charging is slower, much less so with battery preconditioning
    assert charge_time_h(0.1, 0.8, 150, res, temp_c=-10) > 1.3 * charge_time_h(0.1, 0.8, 150, res, temp_c=20)
    assert charge_time_h(0.1, 0.8, 150, hp, temp_c=-10) < 1.25 * charge_time_h(0.1, 0.8, 150, hp, temp_c=20)
    # shuttle (Channel Tunnel): only auxiliary energy
    assert nominal_energy_kwh(hp, 44, 37, 0, 0, 10, "shuttle") < 1.5   # vs ~8 kWh driving 44 km


def test_europe_network_and_afir():
    cur, afir = build_europe(scenario="current"), build_europe(scenario="afir")
    assert sum(n.is_city for n in cur.nodes) == len(EU_CITIES)
    assert len(cur.nodes) == len(afir.nodes)
    for a, b in zip(cur.nodes, afir.nodes):   # AFIR = current + upgrades (clean counterfactual)
        if a.hub:
            assert b.hub and b.hub.power_kw >= a.hub.power_kw
    assert sum(1 for n in afir.nodes if n.hub) > sum(1 for n in cur.nodes if n.hub)
    assert cur.region.currency == "EUR" and cur.tod(18) >= 1.0
    # London is reachable from Paris through the Channel Tunnel shuttle
    o = EnergyOracle(cur, Physics(), VEHICLES["modelthree"], 10)
    p = plan_route(cur, o, cur.city("Paris"), cur.city("London"), 0.9, 8, q=1.2)
    assert p.feasible and any(cur.segs[s].road == "shuttle" for s in p.segs)


def test_winter_truth_and_groups():
    net = build_europe()
    rng = np.random.default_rng(0)
    v = VEHICLES["zoe"]
    seg = next(i for i, s in enumerate(net.segs) if s.road == "motorway")
    warm = np.mean([true_segment_energy(net, seg, TripContext.sample(rng, v, 20, 10), 10, rng)[0] for _ in range(200)])
    cold = np.mean([true_segment_energy(net, seg, TripContext.sample(rng, v, -8, 10), 10, rng)[0] for _ in range(200)])
    assert cold > 1.2 * warm
    assert temp_band(-5) == "cold" and temp_band(15) == "mild" and temp_band(40) == "hot"
    c = Conformal(None)
    c.ratios = np.linspace(0.9, 1.2, 100)
    c.by_kind = {"car": np.linspace(0.9, 1.25, 100)}
    c.by_group = {"car|cold": np.linspace(0.9, 1.4, 100), "car|mild": np.linspace(0.9, 1.1, 10)}
    assert c.factor(0.05, "car", -5) > c.factor(0.05, "car") > c.factor(0.05)
    assert c.factor(0.05, "car", 10) == c.factor(0.05, "car")   # small group → class fallback
