import numpy as np

from evroute.network import build_network, load_stations_csv
from evroute.physics import charge_power_kw, charge_time_h, nominal_energy_kwh
from evroute.planner import shortest_path
from evroute.vehicles import VEHICLES

V = VEHICLES["nexon"]


def test_energy_physics_sanity():
    e = [float(nominal_energy_kwh(V, 100, s, 0, 0, 25)) for s in (40, 80, 120)]
    assert e[0] < e[1] < e[2]                                    # aero drag grows with speed
    assert nominal_energy_kwh(V, 50, 60, 500, 0, 25) > nominal_energy_kwh(V, 50, 60, 0, 0, 25)
    assert nominal_energy_kwh(V, 50, 60, 0, 500, 25) < nominal_energy_kwh(V, 50, 60, 0, 0, 25)  # regen
    assert nominal_energy_kwh(V, 50, 60, 0, 0, 42) > nominal_energy_kwh(V, 50, 60, 0, 0, 24)    # AC load
    wh_km = 1000 * float(nominal_energy_kwh(V, 100, 80, 0, 0, 25)) / 100
    assert 100 < wh_km < 200                                     # realistic highway consumption


def test_charging_curve_tapers():
    assert charge_power_kw(0.9, 60, V) < charge_power_kw(0.3, 60, V)
    assert charge_time_h(0.8, 1.0, 60, V) > charge_time_h(0.3, 0.5, 60, V)   # last 20 % is slowest
    assert charge_time_h(0.5, 0.5, 60, V) == 0


def test_network_connected_and_symmetric():
    net = build_network()
    d = net.city("Delhi")
    for c in net.cities:
        if c != "Delhi":
            assert shortest_path(net, d, net.city(c)), c
    assert len(net.segs) % 2 == 0
    s0, s1 = net.segs[0], net.segs[1]
    assert (s0.a, s0.b) == (s1.b, s1.a) and abs(s0.gain_m - s1.loss_m) < 1e-9


def test_legacy_station_csv(tmp_path):
    p = tmp_path / "charging_stations.csv"
    p.write_text("Station,Latitude,Longitude\nA,18.5,73.8\n")
    df = load_stations_csv(p)
    assert list(df.columns) == ["name", "lat", "lon", "power_kw", "ports", "price_rs_kwh"]
