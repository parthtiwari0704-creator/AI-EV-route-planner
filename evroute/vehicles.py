"""Vehicle profiles — cars and electric two-wheelers.

Values are APPROXIMATE, compiled from typical public specifications for vehicles sold in
India; they are adequate for methodology research but should be checked against official
data sheets before being quoted as vehicle facts.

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

    @property
    def expressway_allowed(self) -> bool:
        return self.kind != "2w"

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
]}

CARS = [k for k, v in VEHICLES.items() if v.kind == "car"]
TWO_WHEELERS = [k for k, v in VEHICLES.items() if v.kind == "2w"]
