"""Physics of EV energy use and charging — hot (India) and cold (Europe) climates.

Nominal (engineering) segment energy, the model a planner can compute from public data:

    m      = kerb mass + payload
    ρ      = 1.225 · (288.15 / T) · exp(−h / 8500)                      air density
    C_rr(T)= C_rr · (1 + 0.004 · max(0, 15 − T))                        stiffer tyres in the cold
    F_road = m g C_rr(T) + ½ ρ C_dA v²                                  rolling + aerodynamic
    E_trac = F_road · d / η_drive
    E_pot  = m g (Δh⁺ / η_drive − η_regen · Δh⁻)                        climbs and regenerative descents
    E_kin  = n_stop(road) · d · ½ m v² · (1 − η_regen) / η_drive         speed-change losses
    E_aux  = (P_aux + P_hvac(T) + P_batt(T)) · d / v
             P_hvac = 0.35 + 0.11·max(0, T−24) + 0.15·max(0, 16−T) / COP(T)   (COP = 1 without heat pump)
             P_batt = 0.8 · clip((5 − T)/20, 0, 1) kW                    battery heating in winter
    E      = max(E_trac + E_pot + E_kin + E_aux, E_aux) / κ(T)
             κ(T)   = 1 − 0.005 · max(0, 10 − T)                         usable capacity of a cold pack

Dividing by κ expresses the cold-capacity loss as extra state-of-charge consumption, so the
planner's SOC book-keeping is unchanged.

Charging follows a constant-current / constant-voltage profile: full power up to ~55 % SOC,
tapering to 50 % of peak at 80 % and ~15 % at 100 % (typical DC fast-charging behaviour). In the
cold the accepted DC power falls unless the battery is preconditioned before the stop.

Road classes: India `expressway`, `nh`, `urban`, `hill`; Europe `motorway`, `trunk`, `urban`,
`hill`, and `shuttle` (vehicle carried on a train, e.g. the Channel Tunnel: auxiliary load only).
"""
from __future__ import annotations

import numpy as np

from .vehicles import Vehicle

G = 9.81
J_PER_KWH = 3.6e6
STOPS_PER_KM = {"expressway": 0.05, "nh": 0.30, "urban": 2.0, "hill": 0.80,
                "motorway": 0.04, "trunk": 0.25, "shuttle": 0.0}


def air_density(temp_c, alt_m=0.0):
    return 1.225 * (288.15 / (np.asarray(temp_c) + 273.15)) * np.exp(-np.asarray(alt_m) / 8500.0)


def heat_pump_cop(temp_c):
    return np.clip(3.0 - 0.07 * (10 - np.asarray(temp_c, float)), 1.3, 3.0)


def hvac_kw(temp_c, heat_pump: bool = False):
    t = np.asarray(temp_c, float)
    heat = 0.15 * np.clip(16 - t, 0, None)
    if heat_pump:
        heat = heat / heat_pump_cop(t)
    return 0.35 + 0.11 * np.clip(t - 24, 0, None) + heat


def battery_heat_kw(temp_c):
    return 0.8 * np.clip((5 - np.asarray(temp_c, float)) / 20, 0, 1)


def cold_capacity(temp_c):
    """Usable fraction of nominal capacity for a pack at ambient temperature T (nominal model)."""
    return 1 - 0.005 * np.clip(10 - np.asarray(temp_c, float), 0, None)


def nominal_energy_kwh(veh: Vehicle, dist_km, speed_kmh, gain_m, loss_m, temp_c, road="nh",
                       payload_kg=None, alt_m=0.0):
    """Vectorised nominal energy (kWh of *state-of-charge*) for road segments."""
    d = np.asarray(dist_km, float) * 1000
    v = np.maximum(np.asarray(speed_kmh, float), 5) / 3.6
    t = np.asarray(temp_c, float)
    m = veh.mass_kg + np.asarray(veh.payload_kg if payload_kg is None else payload_kg, float)
    rho = air_density(t, alt_m)
    stops = np.vectorize(STOPS_PER_KM.get)(road) if not isinstance(road, str) else STOPS_PER_KM[road]
    on_train = (np.asarray(road) == "shuttle")
    crr = veh.crr * (1 + 0.004 * np.clip(15 - t, 0, None))
    f_road = m * G * crr + 0.5 * rho * veh.cda_m2 * v ** 2
    e_trac = f_road * d / veh.eta_drive
    e_pot = m * G * (np.asarray(gain_m) / veh.eta_drive - veh.eta_regen * np.asarray(loss_m))
    e_kin = stops * d / 1000 * 0.5 * m * v ** 2 * (1 - veh.eta_regen) / veh.eta_drive
    hours = d / v / 3600
    p_aux = veh.aux_kw + (hvac_kw(t, veh.heat_pump) + battery_heat_kw(t)) * veh.has_hvac
    e_aux = p_aux * hours * J_PER_KWH
    e = np.where(on_train, e_aux, e_trac + e_pot + e_kin + e_aux)
    return np.maximum(e, e_aux) / J_PER_KWH / cold_capacity(t)


# ---------------------------------------------------------------- charging
def cold_charge_factor(temp_c: float, veh: Vehicle) -> float:
    """Accepted DC power in the cold, relative to the warm value."""
    cold = max(0.0, 5.0 - float(temp_c))
    if veh.precondition:
        return float(np.clip(1 - 0.008 * cold, 0.7, 1.0))
    return float(np.clip(1 - 0.025 * cold, 0.45, 1.0))


def charge_power_kw(soc, station_kw: float, veh: Vehicle, temp_c: float = 25.0):
    peak = min(station_kw, veh.max_dc_kw)
    soc = np.asarray(soc, float)
    if peak <= 22:  # AC / portable charger (all two-wheelers): nearly flat until 90 %
        taper = np.where(soc < 0.9, 1.0, 1.0 - 6.0 * (soc - 0.9))
    else:
        taper = np.interp(soc, [0.0, 0.55, 0.80, 1.0], [1.0, 1.0, 0.5, 0.15])
        peak = peak * cold_charge_factor(temp_c, veh)
    return peak * np.clip(taper, 0.05, 1.0)


def charge_time_h(soc_from: float, soc_to: float, station_kw: float, veh: Vehicle, eff: float = 0.93,
                  temp_c: float = 25.0) -> float:
    """Hours to charge from soc_from to soc_to (fractions), integrating the CC-CV curve."""
    if soc_to <= soc_from:
        return 0.0
    s = np.linspace(soc_from, soc_to, 60)
    p = charge_power_kw(s, station_kw, veh, temp_c)
    return float(np.trapezoid(veh.battery_kwh / (p * eff), s))
