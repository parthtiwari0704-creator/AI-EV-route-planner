"""Energy-consumption models compared in the study.

  legacy_rf   the original project's approach: Random Forest on (distance, speed, temperature)
  physics     nominal longitudinal-dynamics model (no learning)
  gbm         pure machine learning: gradient boosting on all planner-side features
  hybrid      PHYSICS-INFORMED (ours): gradient boosting learns the multiplicative residual
              log(E_true / E_physics); physics carries the extrapolation, ML the corrections

Uncertainty: trip-level split conformal prediction. On held-out calibration trips we compute
r = ΣE_true / ΣE_pred; for risk level α the inflation factor q_α is the ⌈(n+1)(1−α)⌉/n
empirical quantile of r. Because trip-level hidden factors (driver, wind, payload) make
segment errors correlated, calibrating on whole trips — not on segments — is what keeps the
guarantee honest for a route leg.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from .physics import nominal_energy_kwh
from .vehicles import VEHICLES

ML_FEATURES = ["km", "speed", "gain", "loss", "grade_up", "grade_down", "temp", "alt", "road", "hour", "mass", "cda", "crr",
               "eta", "hp"]
HYB_FEATURES = ["speed", "grade_up", "grade_down", "temp", "alt", "road", "hour", "mass", "cda", "crr", "eta", "hp",
                "phys_per_km"]


def physics_kwh(df: pd.DataFrame) -> np.ndarray:
    out = np.empty(len(df))
    for key, idx in df.groupby("veh").indices.items():
        g = df.iloc[idx]
        pay = g.payload.values if "payload" in g else None
        out[idx] = nominal_energy_kwh(VEHICLES[key], g.km.values, g.speed.values, g.gain.values, g.loss.values,
                                      g.temp.values, g.road_name.values, pay, g.alt.values)
    return out


class EnergyModel:
    name = "base"

    def fit(self, df): return self

    def predict(self, df) -> np.ndarray: raise NotImplementedError


class LegacyRF(EnergyModel):
    name = "legacy_rf"

    def fit(self, df):
        self.m = RandomForestRegressor(200, min_samples_leaf=5, n_jobs=-1, random_state=0)
        self.m.fit(df[["km", "speed", "temp"]], df.energy)
        return self

    def predict(self, df):
        return self.m.predict(df[["km", "speed", "temp"]])


class Physics(EnergyModel):
    name = "physics"

    def predict(self, df):
        return physics_kwh(df)


class PureGBM(EnergyModel):
    name = "gbm"

    def fit(self, df):
        self.m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
        self.m.fit(df[ML_FEATURES], df.energy / df.km)  # kWh/km
        return self

    def predict(self, df):
        return np.clip(self.m.predict(df[ML_FEATURES]), 0.02, None) * df.km.values


class Hybrid(EnergyModel):
    name = "hybrid"

    def _X(self, df, phys):
        X = df[[c for c in HYB_FEATURES if c != "phys_per_km"]].copy()
        X["phys_per_km"] = phys / df.km.values
        return X

    def fit(self, df):
        phys = physics_kwh(df)
        y = np.log(df.energy.values / phys)
        self.m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                               l2_regularization=1.0, random_state=0)
        self.m.fit(self._X(df, phys), y)
        return self

    def predict(self, df):
        phys = physics_kwh(df)
        return phys * np.exp(self.m.predict(self._X(df, phys)))


MODELS = {c.name: c for c in (LegacyRF, Physics, PureGBM, Hybrid)}


# ---------------------------------------------------------------- conformal calibration
def temp_band(temp_fc: float) -> str:
    """Forecast-temperature band used as a Mondrian taxonomy (known BEFORE the trip)."""
    return "cold" if temp_fc < 3 else ("hot" if temp_fc > 30 else "mild")


MIN_GROUP = 30


class Conformal:
    """Trip-level split conformal calibration with a Mondrian (group-conditional) taxonomy.

    Groups are defined by quantities the planner knows before departure:
      * vehicle class  — cars, vans and two-wheelers have very different error structures
        (a pillion passenger changes a scooter's mass by ~50 %, a van's load varies 150–1100 kg);
      * forecast-temperature band — winter adds hidden effects (slush, pack temperature,
        heating habits) that widen the error distribution.
    The guarantee then holds within each (class, band) group rather than only on average over
    the mix. Groups with fewer than 30 calibration trips fall back to the class, then to the
    pooled ratios."""

    def __init__(self, model: EnergyModel):
        self.model = model
        self.by_kind: dict[str, np.ndarray] = {}
        self.by_group: dict[str, np.ndarray] = {}

    @staticmethod
    def trip_table(model, cal: pd.DataFrame) -> pd.DataFrame:
        p = model.predict(cal)
        d = cal.assign(p=p, kind=cal.veh.map(lambda k: VEHICLES[k].kind))
        g = d.groupby("trip").agg(energy=("energy", "sum"), p=("p", "sum"), kind=("kind", "first"),
                                  temp=("temp", "first"))
        g["band"] = g.temp.map(temp_band)
        g["r"] = g.energy / g.p
        return g

    def calibrate(self, cal: pd.DataFrame):
        return self.calibrate_table(self.trip_table(self.model, cal))

    def calibrate_table(self, g: pd.DataFrame):
        r = g.r
        self.ratios = np.sort(r.values)
        self.by_kind = {k: np.sort(r[g.kind == k].values) for k in g.kind.unique()}
        self.by_group = {f"{k}|{b}": np.sort(x.r.values) for (k, b), x in g.groupby(["kind", "band"])}
        return self

    @staticmethod
    def _q(ratios: np.ndarray, alpha: float) -> float:
        n = len(ratios)
        k = min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)
        return float(ratios[max(k, 0)])

    def factor(self, alpha: float, kind: str | None = None, temp: float | None = None) -> float:
        """q_α for a trip. kind=None → pooled; temp=None → class-conditional only."""
        if kind and temp is not None:
            r = self.by_group.get(f"{kind}|{temp_band(temp)}")
            if r is not None and len(r) >= MIN_GROUP:
                return self._q(r, alpha)
        r = self.by_kind.get(kind) if kind else None
        return self._q(r if r is not None and len(r) >= MIN_GROUP else self.ratios, alpha)

    def state(self) -> dict:
        return {"ratios": self.ratios, "by_kind": self.by_kind, "by_group": self.by_group}

    def load_state(self, d: dict):
        self.ratios, self.by_kind, self.by_group = d["ratios"], d.get("by_kind", {}), d.get("by_group", {})
        return self


# ---------------------------------------------------------------- evaluation
def split_trips(df, seed=0, frac=(0.6, 0.2, 0.2)):
    rng = np.random.default_rng(seed)
    trips = df.trip.unique()
    rng.shuffle(trips)
    a, b = int(frac[0] * len(trips)), int((frac[0] + frac[1]) * len(trips))
    return (df[df.trip.isin(trips[:a])], df[df.trip.isin(trips[a:b])], df[df.trip.isin(trips[b:])])


def _metrics(df, p):
    seg_ape = np.abs(p - df.energy.values) / df.energy.values
    g = df.assign(p=p).groupby("trip")[["energy", "p"]].sum()
    trip_ape = np.abs(g.p - g.energy) / g.energy
    return {"seg_mape": float(100 * seg_ape.mean()), "trip_mape": float(100 * trip_ape.mean()),
            "trip_bias": float(100 * (g.p.sum() / g.energy.sum() - 1)), "trip_p95_ape": float(100 * np.quantile(trip_ape, 0.95))}


def evaluate_models(df: pd.DataFrame, seed: int = 0) -> dict:
    """In-distribution test + three out-of-distribution shifts."""
    tr, cal, te = split_trips(df, seed)
    res = {"in_distribution": {}}
    fitted = {}
    for k, C in MODELS.items():
        m = C().fit(pd.concat([tr, cal]))
        fitted[k] = m
        res["in_distribution"][k] = _metrics(te, m.predict(te))

    rough = (df.gain + df.loss) / df.km
    hilly_trips = set(df.trip[rough > np.quantile(rough, 0.93)])
    shifts = {
        "unseen_terrain": (~df.trip.isin(hilly_trips), df.trip.isin(hilly_trips)),
        "unseen_heat": (df.true_temp <= 38, df.true_temp > 41),
        "unseen_vehicle": (df.veh != "ioniq", df.veh == "ioniq"),
    }
    for name, (mtr, mte) in shifts.items():
        trips_tr = set(df.trip[mtr]) - set(df.trip[~mtr])  # trips entirely inside the training domain
        dtr = df[df.trip.isin(trips_tr)]
        dte = df[df.trip.isin(set(df.trip[mte]))]
        res[name] = {"n_test_trips": int(dte.trip.nunique())}
        for k, C in MODELS.items():
            m = C().fit(dtr)
            res[name][k] = _metrics(dte, m.predict(dte))
    # conformal coverage of the hybrid on test trips
    hyb = Hybrid().fit(tr)
    cp = Conformal(hyb).calibrate(cal)
    p = hyb.predict(te)
    d = te.assign(p=p, kind=te.veh.map(lambda k: VEHICLES[k].kind))
    g = d.groupby("trip").agg(energy=("energy", "sum"), p=("p", "sum"), kind=("kind", "first"))
    cov, cov_kind = {}, {}
    for a in (0.2, 0.1, 0.05, 0.01):
        q = cp.factor(a)
        cov[str(a)] = {"factor": q, "coverage": float(np.mean(g.energy <= q * g.p)), "target": 1 - a}
        for k in g.kind.unique():
            m = g.kind == k
            pooled = float(np.mean(g.energy[m] <= q * g.p[m]))
            mond = float(np.mean(g.energy[m] <= cp.factor(a, k) * g.p[m]))
            cov_kind.setdefault(k, {})[str(a)] = {"pooled_coverage": pooled, "mondrian_coverage": mond,
                                                  "factor": cp.factor(a, k), "target": 1 - a}
    res["conformal"] = cov
    res["conformal_by_kind"] = cov_kind
    res["_fitted"] = fitted
    return res
