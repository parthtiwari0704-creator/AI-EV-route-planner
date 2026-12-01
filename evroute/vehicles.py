"""Vehicle profiles.

Values are APPROXIMATE, compiled from typical public specifications for vehicles sold in
India; they are adequate for methodology research but should be checked against official
data sheets before being quoted as vehicle facts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Vehicle:
    key: str
    name: str
    battery_kwh: float        # usable capacity
    mass_kg: float            # kerb mass
    cda_m2: float             # drag coefficient × frontal area
    crr: float                # rolling-resistance coefficient
    eta_drive: float          # battery-to-wheel efficiency at the best operating point
    eta_regen: float          # wheel-to-battery recovery on braking / descents
    max_dc_kw: float          # peak DC charging power accepted
    aux_kw: float = 0.25      # electronics etc.

    def as_dict(self):
        return asdict(self)


VEHICLES: dict[str, Vehicle] = {v.key: v for v in [
    Vehicle("tiago", "Tata Tiago EV (LR)", 24.0, 1235, 0.68, 0.0105, 0.88, 0.60, 30),
    Vehicle("nexon", "Tata Nexon EV (LR)", 40.5, 1400, 0.76, 0.0110, 0.88, 0.62, 50),
    Vehicle("zsev", "MG ZS EV", 50.3, 1620, 0.78, 0.0105, 0.89, 0.63, 76),
    Vehicle("atto3", "BYD Atto 3", 60.5, 1750, 0.80, 0.0100, 0.90, 0.65, 80),
    Vehicle("ioniq5", "Hyundai Ioniq 5", 72.6, 2000, 0.81, 0.0100, 0.91, 0.67, 150),
]}
