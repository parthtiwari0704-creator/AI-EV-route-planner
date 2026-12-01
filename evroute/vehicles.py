"""Vehicle profiles — cars, vans and electric two-wheelers for India and Europe.

Values are APPROXIMATE, compiled from typical public specifications; they are adequate for
methodology research but must be checked against official data sheets (and, commercially,
against fleet telematics) before being quoted as vehicle facts.

Cold-climate attributes (Europe):
  heat_pump     cabin heating with a heat pump (COP 1.5–3) instead of a resistive heater
  precondition  the navigation pre-heats the battery before a fast-charging stop, which keeps
                winter DC charging power close to the summer value

Two-wheelers differ from cars in ways that matter for routing:
  * small batteries (≈3–4 kWh) and slow charging (portable / AC, ≈0.75–3 kW)
  * a lower cruising speed on highways; no cabin air-conditioning load
  * payload = rider (+ optional pillion/luggage)
  * NOT permitted on access-controlled expressways in India
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Vehicle:
    key: str
    name: str
    battery_kwh: float        # usable capacity
    mass_kg: float            # kerb mass
    cda_m2: float             # drag coefficient × frontal area (incl. rider for 2W)
    crr: float                # rolling-resistance coefficient
    eta_drive: float          # battery-to-wheel efficiency at the best operating point
    eta_regen: float          # wheel-to-battery recovery on braking / descents
    max_dc_kw: float          # peak charging power the vehicle accepts
    aux_kw: float = 0.25      # electronics etc.
    kind: str = "car"         # "car" | "2w"
    payload_kg: float = 150.0 # planner's default payload (occupants + luggage)
    cruise_kmh: float | None = None  # typical highway cruising speed cap (None = follow traffic)
    has_hvac: bool = True
    portable_kw: float = 0.0  # charging from an ordinary 15 A socket (dhaba, petrol pump) with the portable charger
    heat_pump: bool = False
    precondition: bool = False
    region: str = "in"        # "in" | "eu" — where the model is sold (UI grouping only)
    motorway_ok: bool | None = None  # override: e.g. L3e motorcycles may use EU motorways

    @property
    def expressway_allowed(self) -> bool:
        return self.motorway_ok if self.motorway_ok is not None else self.kind != "2w"

    def as_dict(self):
        d = asdict(self)
        d["expressway_allowed"] = self.expressway_allowed
        return d


VEHICLES: dict[str, Vehicle] = {v.key: v for v in [
    # ---- cars
    Vehicle("tiago", "Tata Tiago EV (LR)", 24.0, 1235, 0.68, 0.0105, 0.88, 0.60, 30),
    Vehicle("nexon", "Tata Nexon EV (LR)", 40.5, 1400, 0.76, 0.0110, 0.88, 0.62, 50),
    Vehicle("zsev", "MG ZS EV", 50.3, 1620, 0.78, 0.0105, 0.89, 0.63, 76),
    Vehicle("atto", "BYD Atto 3", 60.5, 1750, 0.80, 0.0100, 0.90, 0.65, 80),
    Vehicle("ioniq", "Hyundai Ioniq 5", 72.6, 2000, 0.81, 0.0100, 0.91, 0.67, 150),
    # ---- electric two-wheelers (scooters)
    Vehicle("ather", "Ather 450X (2.9 kWh)", 2.6, 111, 0.50, 0.015, 0.88, 0.50, 2.0, aux_kw=0.04,
            kind="2w", payload_kg=85, cruise_kmh=62, has_hvac=False, portable_kw=0.7),
    Vehicle("olapro", "Ola S1 Pro (4 kWh)", 3.7, 116, 0.52, 0.015, 0.87, 0.50, 1.5, aux_kw=0.04,
            kind="2w", payload_kg=85, cruise_kmh=62, has_hvac=False, portable_kw=0.75),
    Vehicle("iqube", "TVS iQube (3.4 kWh)", 3.1, 128, 0.55, 0.016, 0.86, 0.45, 1.5, aux_kw=0.04,
            kind="2w", payload_kg=85, cruise_kmh=55, has_hvac=False, portable_kw=0.65),
    # ---- Europe: cars (usable kWh)
    Vehicle("spring", "Dacia Spring", 25.0, 1050, 0.78, 0.0105, 0.86, 0.58, 30, region="eu"),
    Vehicle("zoe", "Renault Zoe R135 (52 kWh)", 52.0, 1577, 0.72, 0.0100, 0.87, 0.60, 50, region="eu"),
    Vehicle("etwoohe", "Peugeot e-208 (50 kWh)", 46.0, 1530, 0.64, 0.0100, 0.88, 0.62, 100, region="eu"),
    Vehicle("idthree", "Volkswagen ID.3 Pro (58 kWh)", 58.0, 1800, 0.63, 0.0090, 0.90, 0.65, 120,
            heat_pump=True, precondition=True, region="eu"),
    Vehicle("modelthree", "Tesla Model 3 RWD", 57.5, 1765, 0.51, 0.0085, 0.92, 0.68, 170,
            heat_pump=True, precondition=True, region="eu"),
    Vehicle("modely", "Tesla Model Y Long Range", 75.0, 1980, 0.59, 0.0090, 0.91, 0.67, 250,
            heat_pump=True, precondition=True, region="eu"),
    Vehicle("evsix", "Kia EV6 Long Range", 77.4, 2000, 0.70, 0.0090, 0.91, 0.67, 233,
            heat_pump=True, precondition=True, region="eu"),
    Vehicle("enyaq", "Skoda Enyaq 85", 77.0, 2150, 0.71, 0.0090, 0.90, 0.65, 135,
            heat_pump=True, precondition=True, region="eu"),
    # ---- Europe: light commercial vans (B2B fleets) — payload varies strongly from trip to trip
    Vehicle("etransit", "Ford E-Transit (68 kWh)", 68.0, 2700, 1.55, 0.0095, 0.88, 0.60, 115,
            kind="van", payload_kg=600, cruise_kmh=100, region="eu"),
    Vehicle("esprinter", "Mercedes eSprinter (113 kWh)", 113.0, 3000, 1.60, 0.0095, 0.89, 0.62, 115,
            kind="van", payload_kg=700, cruise_kmh=100, heat_pump=True, region="eu"),
    # ---- Europe: L3e electric motorcycle-scooter (allowed on motorways)
    Vehicle("cefour", "BMW CE 04 (8.9 kWh)", 8.5, 231, 0.60, 0.0150, 0.88, 0.50, 6.9, aux_kw=0.05,
            kind="2w", payload_kg=85, cruise_kmh=110, has_hvac=False, portable_kw=2.3, region="eu", motorway_ok=True),
]}

CARS = [k for k, v in VEHICLES.items() if v.kind == "car" and v.region == "in"]
TWO_WHEELERS = [k for k, v in VEHICLES.items() if v.kind == "2w" and v.region == "in"]
EU_CARS = [k for k, v in VEHICLES.items() if v.kind == "car" and v.region == "eu"]
EU_VANS = [k for k, v in VEHICLES.items() if v.kind == "van"]
EU_TWO_WHEELERS = [k for k, v in VEHICLES.items() if v.kind == "2w" and v.region == "eu"]
# vehicles sold in both markets (usable on either network)
REGION_VEHICLES = {"in": CARS + TWO_WHEELERS, "eu": EU_CARS + EU_VANS + EU_TWO_WHEELERS + ["ioniq", "atto", "zsev"]}
