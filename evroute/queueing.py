"""Charger waiting times (M/M/c, Erlang C) and time-of-day tariffs."""
from __future__ import annotations

import math

import numpy as np

SERVICE_H = 0.6  # mean charging session length at a fast-charging hub (hours)
STOP_OVERHEAD_H = 0.15  # pull in, find the charger, plug in, pay, pull out (~9 min per stop)


def arrival_profile(hour: float) -> float:
    """Relative arrivals by hour: morning and evening highway peaks, quiet nights."""
    g = lambda mu, s: math.exp(-0.5 * ((hour - mu) / s) ** 2)  # noqa: E731
    return 0.15 + 0.8 * g(10.5, 2.5) + 1.0 * g(18.5, 2.5)


def erlang_c_wait(lam: float, mu: float, c: int) -> float:
    """Expected waiting time in queue (hours) for M/M/c; inf if unstable."""
    if c <= 0:
        return math.inf
    rho = lam / (c * mu)
    if rho >= 0.98:
        return 3.0  # saturated: cap at 3 h (drivers would go elsewhere)
    a = lam / mu
    s = sum(a ** k / math.factorial(k) for k in range(c))
    top = a ** c / (math.factorial(c) * (1 - rho))
    pw = top / (s + top)
    return pw / (c * mu - lam)


def expected_wait_h(hub, hour: float) -> float:
    lam = hub.busy * hub.ports * 1.1 * arrival_profile(hour % 24)  # vehicles/hour
    return erlang_c_wait(lam, 1 / SERVICE_H, hub.ports)


def tod_multiplier(hour: float) -> float:
    """Illustrative time-of-day tariff: +20 % in evening peak, −15 % at night/early morning."""
    h = hour % 24
    if 18 <= h < 23:
        return 1.2
    if h < 6:
        return 0.85
    return 1.0
