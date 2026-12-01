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

ML_FEATURES = ["km", "speed", "gain", "loss", "grade_up", "grade_down", "temp", "alt", "road", "hour", "mass", "cda", "crr", "eta"]
HYB_FEATURES = ["speed", "grade_up", "grade_down", "temp", "alt", "road", "hour", "mass", "cda", "crr", "eta", "phys_per_km"]


def physics_kwh(df: pd.DataFrame, payload: float = 150.0) -> np.ndarray:
    out = np.empty(len(df))
    for key, idx in df.groupby("veh").indices.items():
        g = df.iloc[idx]
        out[idx] = nominal_energy_kwh(VEHICLES[key], g.km.values, g.speed.values, g.gain.values, g.loss.values,
                                      g.temp.values, g.road_name.values, payload, g.alt.values)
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
class Conformal:
    def __init__(self, model: EnergyModel):
        self.model = model

    def calibrate(self, cal: pd.DataFrame):
        p = self.model.predict(cal)
        g = cal.assign(p=p).groupby("trip")[["energy", "p"]].sum()
        self.ratios = np.sort((g.energy / g.p).values)
        return self

    def factor(self, alpha: float) -> float:
        n = len(self.ratios)
        k = min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)
        return float(self.ratios[max(k, 0)])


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
        "unseen_vehicle": (df.veh != "ioniq5", df.veh == "ioniq5"),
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
    g = te.assign(p=p).groupby("trip")[["energy", "p"]].sum()
    cov = {}
    for a in (0.2, 0.1, 0.05, 0.01):
        q = cp.factor(a)
        cov[str(a)] = {"factor": q, "coverage": float(np.mean(g.energy <= q * g.p)), "target": 1 - a}
    res["conformal"] = cov
    res["_fitted"] = fitted
    return res
