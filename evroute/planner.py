"""Route + charging planning.

Risk-aware label-setting (ours)
  A label at a node is (J, t, cost, soc0, E_leg, path) where soc0 is the state of charge at the
  start of the current leg (last charging stop or origin) and E_leg the predicted energy since.
  Feasibility uses the conformal factor q_α:   soc0·C − q_α·E_leg ≥ reserve·C
  so every leg is completed with probability ≥ 1 − α (trip-level split conformal guarantee).
  At a charging hub a label may charge to a target in {30, 40, …, 100 %}; charging time follows
  the CC-CV curve, waiting time Erlang-C for the arrival hour, energy cost the time-of-day tariff.
  Objective J = travel + wait + charge time + cost / value-of-time. Labels are pruned by
  Pareto dominance on (J, safe SOC) and A* uses a straight-line time lower bound.

Baselines
  naive          shortest-distance path, charge to 100 % whenever the next hub looks unreachable
                 (median energy, no margin)
  deterministic  same label-setting optimiser with median energy (q = 1)
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .energy_model import EnergyModel
from .network import Network, charge_point, haversine_km
from .physics import charge_time_h
from .queueing import STOP_OVERHEAD_H, expected_wait_h
from .simulator import allowed, features, planned_speed
from .vehicles import Vehicle

TARGETS = np.round(np.arange(0.3, 1.001, 0.1), 2)


@dataclass
class Stop:
    node: int
    arrive_soc: float          # planned (median) SOC on arrival
    target_soc: float
    wait_h: float
    charge_h: float
    cost_rs: float
    arrive_hour: float


@dataclass
class Plan:
    method: str
    feasible: bool
    segs: list[int] = field(default_factory=list)
    stops: list[Stop] = field(default_factory=list)
    drive_h: float = 0.0
    wait_h: float = 0.0
    charge_h: float = 0.0
    cost_rs: float = 0.0
    km: float = 0.0
    arrive_soc: float = 0.0
    soc_profile: list[tuple[float, float, float]] = field(default_factory=list)  # (km, median soc, safe soc)
    q: float = 1.0
    labels_created: int = 0

    @property
    def total_h(self):
        return self.drive_h + self.wait_h + self.charge_h


class EnergyOracle:
    """Caches per-segment predicted energy for one vehicle/temperature, per hour of day."""

    def __init__(self, net: Network, model: EnergyModel, veh: Vehicle, temp_c: float, payload: float | None = None):
        self.net, self.model, self.veh, self.temp, self.payload = net, model, veh, temp_c, payload
        self.cache: dict[int, np.ndarray] = {}

    def energy(self, seg: int, hour: float) -> float:
        h = int(hour) % 24
        if h not in self.cache:
            rows = [features(self.net, i, self.veh, self.temp, h + 0.5, self.payload) for i in range(len(self.net.segs))]
            self.cache[h] = np.asarray(self.model.predict(pd.DataFrame(rows)))
        return float(self.cache[h][seg])

    def drive_h(self, seg: int, hour: float) -> float:
        s = self.net.segs[seg]
        return s.km / planned_speed(s.road, hour % 24, self.veh)

    def allowed(self, seg: int) -> bool:
        return allowed(self.net, seg, self.veh)


def _lb_hours(net, a, b):
    na, nb = net.nodes[a], net.nodes[b]
    return haversine_km(na.lat, na.lon, nb.lat, nb.lon) / 130.0  # admissible for 112 km/h motorways


def plan_route(net: Network, oracle: EnergyOracle, origin: int, dest: int, soc_start: float, depart_hour: float,
               q: float = 1.0, reserve: float = 0.10, value_of_time_rs: float | None = None, max_labels: int = 10,
               method: str = "risk_aware", stop_penalty_h: float = 0.0) -> Plan:
    """`stop_penalty_h` adds a comfort cost per charging stop to the objective only (not to the
    reported time): the consumer app uses ~0.3 h so plans prefer fewer, longer stops. The research
    experiments use 0."""
    C = oracle.veh.battery_kwh
    if value_of_time_rs is None:
        value_of_time_rs = net.region.value_of_time
    cnt = itertools.count()
    # label: (J, tie, node, t, cost, soc0, e_leg, parent, action)
    start = (0.0, next(cnt), origin, 0.0, 0.0, soc_start, 0.0, None, None)
    heap = [(_lb_hours(net, origin, dest), start)]
    kept: dict[int, list[tuple[float, float]]] = {}
    created = 1
    best = None

    def dominated(node, J, safe):
        for J2, s2 in kept.get(node, []):
            if J2 <= J + 1e-9 and s2 >= safe - 1e-9:
                return True
        return False

    def keep(node, J, safe):
        lst = [(J2, s2) for J2, s2 in kept.get(node, []) if not (J <= J2 and safe >= s2)]
        lst.append((J, safe))
        kept[node] = lst

    while heap:
        f, lab = heapq.heappop(heap)
        J, _, node, t, cost, soc0, e_leg, parent, action = lab
        safe = soc0 - q * e_leg / C
        if node == dest:
            best = lab
            break
        if dominated(node, J, safe) or len(kept.get(node, [])) >= max_labels:
            continue
        keep(node, J, safe)
        hour = (depart_hour + t) % 24
        options = [(lab, 0.0)]
        hub = charge_point(net.nodes[node], oracle.veh)
        if hub is not None and node != origin or (hub is not None and soc_start < 0.5 and node == origin):
            soc_mean = soc0 - e_leg / C
            wait = expected_wait_h(hub, hour) + STOP_OVERHEAD_H
            for tgt in TARGETS:
                if tgt <= soc_mean + 0.05:
                    continue
                ch = charge_time_h(max(soc_mean, 0.0), tgt, hub.power_kw, oracle.veh, temp_c=oracle.temp)
                kwh = (tgt - max(soc_mean, 0.0)) * C / 0.93
                price = kwh * hub.price_rs_kwh * net.tod(hour + wait)
                t2, c2 = t + wait + ch, cost + price
                J2 = J + wait + ch + price / value_of_time_rs + stop_penalty_h
                new = (J2, next(cnt), node, t2, c2, float(tgt), 0.0, lab,
                       ("charge", node, float(max(soc_mean, 0.0)), float(tgt), wait, ch, price, hour))
                options.append((new, 1.0))
        for opt, _ in options:
            J0, _, _, t0, c0, s0, e0, _, _ = opt
            h0 = (depart_hour + t0) % 24
            for si in net.adj[node]:
                if not oracle.allowed(si):
                    continue
                s = net.segs[si]
                if parent is not None and opt is lab and action and action[0] == "drive" and net.segs[action[1]].a == s.b:
                    continue  # no U-turn
                e = oracle.energy(si, h0)
                dt = oracle.drive_h(si, h0)
                e1 = e0 + e
                if s0 - q * e1 / C < reserve:
                    continue
                t1 = t0 + dt
                J1 = J0 + dt
                lab1 = (J1, next(cnt), s.b, t1, c0, s0, e1, opt, ("drive", si))
                created += 1
                if not dominated(s.b, J1, s0 - q * e1 / C):
                    heapq.heappush(heap, (J1 + _lb_hours(net, s.b, dest), lab1))
    if best is None:
        return Plan(method, False, q=q, labels_created=created)
    return _reconstruct(net, oracle, best, method, q, soc_start, created)


def _reconstruct(net, oracle, lab, method, q, soc_start, created) -> Plan:
    chain = []
    while lab is not None:
        chain.append(lab)
        lab = lab[7]
    chain.reverse()
    C = oracle.veh.battery_kwh
    p = Plan(method, True, q=q, labels_created=created)
    km = 0.0
    p.soc_profile.append((0.0, soc_start, soc_start))
    for lab in chain[1:]:
        act = lab[8]
        if act[0] == "drive":
            si = act[1]
            p.segs.append(si)
            km += net.segs[si].km
            soc0, e = lab[5], lab[6]
            p.soc_profile.append((km, soc0 - e / C, soc0 - q * e / C))
        else:
            _, node, s_in, tgt, wait, ch, price, hour = act
            p.stops.append(Stop(node, s_in, tgt, wait, ch, price, hour))
            p.soc_profile.append((km, tgt, tgt))
    last = chain[-1]
    p.cost_rs = last[4]
    p.km = km
    p.wait_h = sum(s.wait_h for s in p.stops)
    p.charge_h = sum(s.charge_h for s in p.stops)
    p.drive_h = last[3] - p.wait_h - p.charge_h
    p.arrive_soc = p.soc_profile[-1][1]
    return p


# ---------------------------------------------------------------- naive baseline
def shortest_path(net: Network, origin: int, dest: int, veh: Vehicle | None = None) -> list[int]:
    dist = {origin: 0.0}
    prev: dict[int, int] = {}
    heap = [(0.0, origin)]
    done = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == dest:
            break
        for si in net.adj[u]:
            if veh is not None and not allowed(net, si, veh):
                continue
            s = net.segs[si]
            nd = d + s.km
            if nd < dist.get(s.b, np.inf):
                dist[s.b] = nd
                prev[s.b] = si
                heapq.heappush(heap, (nd, s.b))
    if dest not in prev and dest != origin:
        return []
    segs, n = [], dest
    while n != origin:
        segs.append(prev[n]); n = net.segs[prev[n]].a
    return segs[::-1]


def plan_naive(net: Network, oracle: EnergyOracle, origin: int, dest: int, soc_start: float, depart_hour: float,
               reserve: float = 0.10, value_of_time_rs: float | None = None) -> Plan:
    segs = shortest_path(net, origin, dest, oracle.veh)
    C = oracle.veh.battery_kwh
    p = Plan("naive", True, segs=segs, q=1.0)
    soc, t, km, cost = soc_start, 0.0, 0.0, 0.0
    p.soc_profile.append((0.0, soc, soc))
    for k, si in enumerate(segs):
        node = net.segs[si].a
        hub = charge_point(net.nodes[node], oracle.veh)
        hour = (depart_hour + t) % 24
        # energy to the next hub along the path (or destination)
        need, j, h2 = 0.0, k, hour
        while j < len(segs):
            need += oracle.energy(segs[j], h2)
            h2 += oracle.drive_h(segs[j], h2)
            if charge_point(net.nodes[net.segs[j].b], oracle.veh) is not None or j == len(segs) - 1:
                break
            j += 1
        if hub is not None and k > 0 and soc - need / C < reserve:
            wait = expected_wait_h(hub, hour) + STOP_OVERHEAD_H
            ch = charge_time_h(soc, 1.0, hub.power_kw, oracle.veh, temp_c=oracle.temp)
            price = (1.0 - soc) * C / 0.93 * hub.price_rs_kwh * net.tod(hour + wait)
            p.stops.append(Stop(node, soc, 1.0, wait, ch, price, hour))
            t += wait + ch; cost += price; soc = 1.0
            p.soc_profile.append((km, soc, soc))
        e = oracle.energy(si, (depart_hour + t) % 24)
        t += oracle.drive_h(si, (depart_hour + t) % 24)
        soc -= e / C; km += net.segs[si].km
        p.soc_profile.append((km, soc, soc))
        if soc < 0:
            p.feasible = False
    p.km, p.cost_rs, p.arrive_soc = km, cost, soc
    p.wait_h = sum(s.wait_h for s in p.stops); p.charge_h = sum(s.charge_h for s in p.stops)
    p.drive_h = t - p.wait_h - p.charge_h
    return p
