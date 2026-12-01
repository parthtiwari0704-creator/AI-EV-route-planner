"""Stochastic ground-truth trip simulator.

The planner knows the route geometry, the vehicle and the weather forecast. The "real world"
adds effects it cannot observe in advance:

trip-level (shared by every segment of a trip, so errors are CORRELATED along a route)
  driver aggressiveness, preferred speed, payload, tyre condition (C_rr), AC usage habit,
  wind speed and direction
segment-level
  traffic speed (hour-of-day dependent), local noise
physics the nominal model omits
  motor efficiency map (efficiency falls at very low and very high speed), battery I²R losses
  that grow with power, battery thermal management above 35 °C, temperature-forecast error
winter (Europe) — hidden from the planner
  wet / slushy roads below +3 °C (rolling resistance ×1.1–1.5), vehicle-specific cold-capacity
  loss, cabin-heating habit, battery heating that depends on the (unknown) pack temperature

The same simulator generates the training data for the energy models and executes planned
routes in the Monte Carlo evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .network import FREE_SPEED, Network
from .physics import G, J_PER_KWH, STOPS_PER_KM, air_density, battery_heat_kw, hvac_kw
from .vehicles import VEHICLES, Vehicle

ROAD_CODE = {"expressway": 0, "nh": 1, "urban": 2, "hill": 3, "motorway": 4, "trunk": 5, "shuttle": 6}


def traffic_factor(road: str, hour: float) -> float:
    """Ratio of actual to free-flow speed by time of day (urban congestion peaks 9h and 19h)."""
    g = lambda mu, s: np.exp(-0.5 * ((hour - mu) / s) ** 2)  # noqa: E731
    if road == "urban":
        return float(1 - 0.45 * g(9.5, 1.5) - 0.5 * g(19, 2.0))
    if road == "shuttle":
        return 1.0
    if road in ("nh", "trunk"):
        return float(1 - 0.12 * g(10, 2.5) - 0.12 * g(18.5, 2.5))
    return float(1 - 0.05 * g(18, 3))


@dataclass
class TripContext:
    vehicle: Vehicle
    temp_c: float
    hour: float
    aggressiveness: float = 1.0
    speed_pref: float = 1.0
    payload_kg: float = 150.0
    crr_mult: float = 1.0
    ac_mult: float = 1.0
    wind_ms: float = 0.0
    wind_dir: float = 0.0     # radians
    temp_fc_err: float = 0.0
    road_wet_mult: float = 1.0   # winter: wet / slush
    cap_coef: float = 0.005      # cold-capacity loss per °C below 10 °C (vehicle- and age-specific)
    batt_heat_mult: float = 1.0

    @staticmethod
    def sample(rng, vehicle: Vehicle, temp_c: float, hour: float) -> "TripContext":
        # cars: 1–5 occupants + luggage; two-wheelers: rider, sometimes a pillion and luggage
        payload = {"car": (80, 420), "2w": (65, 175), "van": (150, 1100)}[vehicle.kind]
        ctx = TripContext(vehicle, temp_c, hour, aggressiveness=float(rng.lognormal(0, 0.15)),
                          speed_pref=float(rng.uniform(0.88, 1.10)), payload_kg=float(rng.uniform(*payload)),
                          crr_mult=float(rng.lognormal(0, 0.10)), ac_mult=float(rng.uniform(0.6, 1.5)),
                          wind_ms=float(abs(rng.normal(0, 3.5))), wind_dir=float(rng.uniform(0, 2 * np.pi)),
                          temp_fc_err=float(rng.normal(0, 2.0)))
        # winter draws (always drawn, so random streams stay aligned across climates)
        wet = rng.uniform() < (0.45 if temp_c < 3 else 0.15)
        slush = float(rng.uniform(1.1, 1.5) if temp_c < 3 else rng.uniform(1.02, 1.12))
        ctx.road_wet_mult = slush if wet else 1.0
        ctx.cap_coef = float(0.005 * rng.uniform(0.5, 1.8))
        ctx.batt_heat_mult = float(rng.uniform(0.4, 1.8))
        return ctx


def planned_speed(road: str, hour: float, veh: Vehicle | None = None) -> float:
    v = FREE_SPEED[road] * traffic_factor(road, hour)
    return min(v, veh.cruise_kmh) if veh is not None and veh.cruise_kmh else v


def allowed(net: Network, seg_idx: int, veh: Vehicle) -> bool:
    """Small two-wheelers may not use access-controlled expressways / motorways."""
    return veh.expressway_allowed or net.segs[seg_idx].road not in ("expressway", "motorway")


def true_segment_energy(net: Network, seg_idx: int, ctx: TripContext, hour: float, rng) -> tuple[float, float]:
    """Return (energy kWh, driving hours) for one segment under the true conditions."""
    s = net.segs[seg_idx]
    v_kmh = FREE_SPEED[s.road] * traffic_factor(s.road, hour) * ctx.speed_pref * rng.uniform(0.9, 1.05)
    veh = ctx.vehicle
    v_kmh = min(v_kmh, 125.0 if veh.cruise_kmh is None else veh.cruise_kmh * ctx.speed_pref)
    v = v_kmh / 3.6
    a, b = net.nodes[s.a], net.nodes[s.b]
    heading = np.arctan2(b.lat - a.lat, b.lon - a.lon)
    head_wind = ctx.wind_ms * np.cos(heading - ctx.wind_dir)
    v_air = max(v + head_wind, 0.0)
    m = veh.mass_kg + ctx.payload_kg
    d = s.km * 1000
    temp = ctx.temp_c
    rho = air_density(temp, s.alt_m)
    if s.road == "shuttle":                                              # on the train: only cabin load
        hours = s.km / FREE_SPEED["shuttle"]
        p = veh.aux_kw + (hvac_kw(temp, veh.heat_pump) * ctx.ac_mult if veh.has_hvac else 0.0)
        return float(p * hours * rng.lognormal(0, 0.03)), float(hours)
    eta = veh.eta_drive * (1 - 0.07 * ((v_kmh - 65) / 55) ** 2)         # motor/inverter efficiency map
    crr = veh.crr * ctx.crr_mult * (1 + 0.005 * max(0.0, 15 - temp)) * ctx.road_wet_mult
    f = m * G * crr + 0.5 * rho * veh.cda_m2 * v_air ** 2
    e_trac = f * d / eta
    e_pot = m * G * (s.gain_m / eta - veh.eta_regen * s.loss_m)
    stops = STOPS_PER_KM[s.road] * (1 + 1.5 * (ctx.aggressiveness - 1))
    e_kin = max(stops, 0) * s.km * 0.5 * m * (v * ctx.aggressiveness ** 0.5) ** 2 * (1 - veh.eta_regen) / eta
    hours = d / v / 3600
    if veh.has_hvac:
        p_hvac = hvac_kw(temp, veh.heat_pump) * ctx.ac_mult + 0.5 * max(0.0, (temp - 35) / 10)  # cabin + battery cooling
        p_hvac += float(battery_heat_kw(temp)) * ctx.batt_heat_mult                      # battery heating
    else:  # two-wheeler: passively cooled pack loses a little efficiency in heat
        p_hvac = 0.0
        eta *= 1 - 0.02 * max(0.0, (temp - 35) / 10)
    e_aux = (veh.aux_kw + p_hvac) * hours * J_PER_KWH
    e = (e_trac + e_pot + e_kin) / J_PER_KWH
    p_avg = max(e / hours, 0.0)
    e *= 1 + 0.025 * (p_avg / 20.0) ** 2                                  # battery I²R losses
    e = max(e + e_aux / J_PER_KWH, e_aux / J_PER_KWH)
    e /= 1 - ctx.cap_coef * max(0.0, 10 - temp)                          # cold pack: less usable capacity
    return float(e * rng.lognormal(0, 0.03)), float(hours)


def features(net: Network, seg_idx: int, veh: Vehicle, temp_fc: float, hour: float, payload_kg: float | None = None) -> dict:
    """What the planner knows before the trip (no trip-level hidden factors)."""
    s = net.segs[seg_idx]
    payload_kg = veh.payload_kg if payload_kg is None else payload_kg
    return {"km": s.km, "speed": planned_speed(s.road, hour, veh), "gain": s.gain_m, "loss": s.loss_m,
            "grade_up": s.gain_m / (s.km * 10), "grade_down": s.loss_m / (s.km * 10), "temp": temp_fc,
            "alt": s.alt_m, "road": ROAD_CODE[s.road], "hour": hour, "mass": veh.mass_kg + payload_kg,
            "cda": veh.cda_m2, "crr": veh.crr, "eta": veh.eta_drive, "battery": veh.battery_kwh, "veh": veh.key,
            "hp": float(veh.heat_pump and veh.has_hvac), "payload": payload_kg,
            "road_name": s.road}


def random_trip(net: Network, rng, n_min: int = 3, n_max: int = 14, veh: Vehicle | None = None) -> list[int]:
    """Random walk without immediate U-turns (respecting the vehicle's road restrictions)."""
    ok = (lambda i: True) if veh is None else (lambda i: allowed(net, i, veh))  # noqa: E731
    seg = int(rng.choice([i for i in range(len(net.segs)) if ok(i)]))
    path = [seg]
    for _ in range(int(rng.integers(n_min, n_max + 1)) - 1):
        nxt = [i for i in net.adj[net.segs[path[-1]].b] if net.segs[i].b != net.segs[path[-1]].a and ok(i)]
        if not nxt:
            break
        path.append(int(rng.choice(nxt)))
    return path


EU_MONTHLY = {  # approximate mean daytime temperature by climate zone (°C)
    "nordic": [-3, -3, 1, 6, 12, 16, 19, 18, 13, 7, 2, -2],
    "continental": [0, 2, 6, 11, 16, 19, 21, 21, 16, 11, 5, 1],
    "atlantic": [5, 6, 9, 12, 15, 18, 20, 20, 17, 13, 8, 6],
    "med": [10, 11, 14, 17, 21, 25, 28, 28, 24, 19, 14, 11],
}
SEASON_MONTHS = {"winter": (12, 1, 2), "summer": (6, 7, 8), "any": tuple(range(1, 13))}


def climate_temp(rng, month: int | None = None, region: str = "in", zone: str = "continental",
                 season: str = "any") -> float:
    """India (north/central): mild winters, very hot pre-monsoon summers.
    Europe: monthly means per climate zone, with day-to-day and cold-snap variability."""
    if month is None:
        month = int(rng.choice(SEASON_MONTHS[season]))
    if region == "eu":
        base = EU_MONTHLY[zone][month - 1]
        t = base + rng.normal(0, 4.0)
        if month in (12, 1, 2) and rng.uniform() < 0.15:   # cold snap
            t -= rng.uniform(5, 12)
        return float(t)
    base = {1: 15, 2: 19, 3: 25, 4: 31, 5: 35, 6: 34, 7: 31, 8: 30, 9: 30, 10: 27, 11: 21, 12: 16}[month]
    return float(base + rng.normal(0, 4) + rng.uniform(-4, 7))


def trip_zone(net: Network, node: int) -> str:
    from .europe import ZONE

    return ZONE.get(net.country.get(node, ""), "continental")


def generate_dataset(net: Network, n_trips: int = 4000, seed: int = 0, vehicles=None, trip_offset: int = 0,
                     season: str = "any") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    reg = net.region.key
    if vehicles is None:
        from .vehicles import REGION_VEHICLES

        vehicles = REGION_VEHICLES[reg]
    rows = []
    for t in range(trip_offset, trip_offset + n_trips):
        veh = VEHICLES[str(rng.choice(vehicles))]
        n_max = 6 if veh.kind == "2w" and veh.region == "in" else 14  # Indian scooter trips are shorter
        path = random_trip(net, rng, n_max=n_max, veh=veh)
        temp = climate_temp(rng, region=reg, zone=trip_zone(net, net.segs[path[0]].a), season=season)
        hour = float(rng.uniform(5, 23))
        ctx = TripContext.sample(rng, veh, temp, hour)
        h = hour
        for si in path:
            e, dt = true_segment_energy(net, si, ctx, h, rng)
            f = features(net, si, veh, temp + ctx.temp_fc_err, h)
            f.update(trip=t, seg=si, energy=e, hours=dt, true_temp=temp, region=reg)
            rows.append(f)
            h = (h + dt) % 24
    return pd.DataFrame(rows)
