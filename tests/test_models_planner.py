import numpy as np
import pytest

from evroute.energy_model import Conformal, Hybrid, LegacyRF, split_trips
from evroute.evaluate import execute
from evroute.network import build_network
from evroute.planner import EnergyOracle, plan_naive, plan_route
from evroute.simulator import generate_dataset
from evroute.vehicles import VEHICLES


@pytest.fixture(scope="module")
def setup():
    net = build_network()
    df = generate_dataset(net, 1500, seed=3)
    tr, cal, te = split_trips(df, 3)
    m = Hybrid().fit(tr)
    return net, df, tr, cal, te, m, Conformal(m).calibrate(cal)


def test_hybrid_beats_original_rf(setup):
    net, df, tr, cal, te, m, cp = setup
    rf = LegacyRF().fit(tr)
    err = lambda p: np.mean(np.abs(p - te.energy) / te.energy)  # noqa: E731
    assert err(m.predict(te)) < err(rf.predict(te))


def test_conformal_coverage_close_to_target(setup):
    net, df, tr, cal, te, m, cp = setup
    from evroute.vehicles import VEHICLES as V

    d = te.assign(p=m.predict(te), kind=te.veh.map(lambda k: V[k].kind))
    g = d.groupby("trip").agg(energy=("energy", "sum"), p=("p", "sum"), kind=("kind", "first"))
    for kind in ("car", "2w"):
        gk = g[g.kind == kind]
        for a in (0.2, 0.1):
            cov = np.mean(gk.energy <= cp.factor(a, kind) * gk.p)   # Mondrian: guarantee holds per class
            assert cov >= 1 - a - 0.12, (kind, a, cov)   # ~200 test trips per class -> ±0.06 sampling noise
    assert cp.factor(0.05, "car") > cp.factor(0.2, "car") > 1.0
    assert cp.factor(0.05, "2w") > cp.factor(0.05, "car")            # scooters are less predictable


def test_planner_respects_reserve_and_uses_hubs(setup):
    net, df, tr, cal, te, m, cp = setup
    o = EnergyOracle(net, m, VEHICLES["nexon"], 30)
    q = cp.factor(0.1)
    p = plan_route(net, o, net.city("Delhi"), net.city("Lucknow"), 0.9, 7, q=q)
    assert p.feasible and p.segs
    assert min(x[2] for x in p.soc_profile) >= 0.10 - 1e-9          # safe SOC never below reserve
    assert all(net.nodes[s.node].hub is not None for s in p.stops)
    d = plan_route(net, o, net.city("Delhi"), net.city("Lucknow"), 0.9, 7, q=1.0)
    assert d.total_h <= p.total_h + 1e-6                              # safety costs time, never saves it


def test_risk_aware_strands_less_than_deterministic(setup):
    net, df, tr, cal, te, m, cp = setup
    o = EnergyOracle(net, m, VEHICLES["nexon"], 34)
    a, b = net.city("Delhi"), net.city("Lucknow")
    det = plan_route(net, o, a, b, 0.9, 7, q=1.0)
    risk = plan_route(net, o, a, b, 0.9, 7, q=cp.factor(0.05))
    sd = np.mean([execute(net, det, o, 0.9, 7, np.random.default_rng(i))["min_soc"] < 0.1 for i in range(150)])
    sr = np.mean([execute(net, risk, o, 0.9, 7, np.random.default_rng(i))["min_soc"] < 0.1 for i in range(150)])
    assert sr < sd


def test_naive_baseline_runs(setup):
    net, df, tr, cal, te, m, cp = setup
    o = EnergyOracle(net, m, VEHICLES["zsev"], 30)
    p = plan_naive(net, o, net.city("Mumbai"), net.city("Pune"), 0.9, 8)
    assert p.segs and p.km > 100
