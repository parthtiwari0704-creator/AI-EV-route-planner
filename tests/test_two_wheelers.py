from evroute.energy_model import Physics
from evroute.network import build_network
from evroute.physics import charge_time_h, nominal_energy_kwh
from evroute.planner import EnergyOracle, plan_route, shortest_path
from evroute.vehicles import TWO_WHEELERS, VEHICLES


def test_scooter_physics_realistic():
    for k in TWO_WHEELERS:
        v = VEHICLES[k]
        wh_km = 1000 * float(nominal_energy_kwh(v, 10, 45, 0, 0, 35)) / 10
        assert 15 < wh_km < 45, (k, wh_km)                           # typical scooter consumption
        hot, mild = nominal_energy_kwh(v, 10, 45, 0, 0, 44), nominal_energy_kwh(v, 10, 45, 0, 0, 24)
        assert hot <= mild          # no AC load: heat only changes air density (thinner air, less drag)
    car = VEHICLES["nexon"]
    assert nominal_energy_kwh(car, 10, 45, 0, 0, 44) > 1.1 * nominal_energy_kwh(car, 10, 45, 0, 0, 24)  # cars pay for AC
    assert charge_time_h(0.2, 0.8, 60, VEHICLES["ather"]) > charge_time_h(0.2, 0.8, 60, VEHICLES["nexon"]) * 0.5


def test_scooters_never_use_expressways():
    net = build_network()
    a, b = net.city("Mumbai"), net.city("Pune")
    assert all(net.segs[s].road == "expressway" for s in shortest_path(net, a, b, VEHICLES["nexon"]))
    assert all(net.segs[s].road != "expressway" for s in shortest_path(net, a, b, VEHICLES["ather"]))
    o = EnergyOracle(net, Physics(), VEHICLES["olapro"], 30)
    p = plan_route(net, o, net.city("Delhi"), net.city("Meerut"), 1.0, 8, q=1.1)
    assert p.feasible and all(net.segs[s].road != "expressway" for s in p.segs)
    assert all(o.drive_h(s, 10) >= net.segs[s].km / 62 - 1e-9 for s in p.segs)   # speed capped at cruise speed
