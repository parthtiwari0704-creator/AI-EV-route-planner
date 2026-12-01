"""Live adapters with recorded-style fake responses (no network in CI)."""
import pytest

from evroute import live
from evroute.energy_model import Physics
from evroute.planner import EnergyOracle, plan_route
from evroute.vehicles import VEHICLES


def fake_fetch(url, params=None, ttl=None):
    if "/route/v1/" in url:
        coords = [(52.37 - 0.01 * i, 4.90 + 0.02 * i) for i in range(101)]   # ~170 km line
        ann = [1.7] * 100
        return {"code": "Ok", "routes": [{"geometry": live.encode_polyline(coords), "distance": 172000, "duration": 6000,
                                           "legs": [{"annotation": {"distance": [a * 1000 for a in ann],
                                                                    "duration": [a / 110 * 3600 for a in ann]}}]}]}
    if "elevation" in url:
        n = len(params["latitude"].split(","))
        return {"elevation": [10.0 + i for i in range(n)]}
    if "forecast" in url:
        return {"hourly": {"temperature_2m": [-3.0] * 72, "wind_speed_10m": [10] * 72, "wind_direction_10m": [0] * 72}}
    if "openchargemap" in url:
        assert params["key"] and params["polyline"]
        return [{"ID": i, "AddressInfo": {"Title": f"HPC {i}", "Latitude": 52.37 - 0.01 * k, "Longitude": 4.90 + 0.02 * k + 0.004},
                 "Connections": [{"PowerKW": 150, "Quantity": 4}], "NumberOfPoints": 4, "UsageCost": "€0,59/kWh",
                 "StatusType": {"IsOperational": True}} for i, k in enumerate((25, 50, 75))] + \
               [{"ID": 99, "AddressInfo": {"Title": "slow", "Latitude": 52.0, "Longitude": 5.5}, "Connections": [{"PowerKW": 11}]}]
    raise AssertionError(url)


def test_polyline_roundtrip():
    pts = [(52.1, 4.3), (51.99999, 4.40001), (-33.9, 151.2)]
    back = live.decode_polyline(live.encode_polyline(pts))
    assert all(abs(a - c) < 1e-5 and abs(b - d) < 1e-5 for (a, b), (c, d) in zip(pts, back))
    assert live.parse_price("€0,59/kWh", 0.5) == 0.59 and live.parse_price("free", 0.5) == 0.5


def test_live_network(monkeypatch):
    monkeypatch.setattr(live, "fetch_json", fake_fetch)
    monkeypatch.setattr(live.CFG, "ocm_key", "test")
    net, a, b, meta = live.build_live_network("Amsterdam", "52.0,6.9", "eu")
    hubs = [n for n in net.nodes if n.hub]
    assert len(hubs) == 3 and all(h.hub.price_rs_kwh == 0.59 for h in hubs)
    assert meta["routes"][0]["chargers_on_route"] == 3 and meta["attribution"]
    o = EnergyOracle(net, Physics(), VEHICLES["spring"], -3)
    p = plan_route(net, o, a, b, 0.9, 8, q=1.25)
    assert p.feasible and len(p.stops) >= 1 and 165 < p.km < 185
    assert live.forecast_temp(52, 5)["temp_c"] == -3.0


def test_missing_key_raises(monkeypatch):
    monkeypatch.setattr(live, "fetch_json", fake_fetch)
    monkeypatch.setattr(live.CFG, "ocm_key", "")
    with pytest.raises(live.LiveDataError):
        live.build_live_network("Amsterdam", "Utrecht", "eu")
