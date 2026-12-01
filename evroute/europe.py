"""Pan-European motorway network (TEN-T core corridors) with fast-charging hubs.

78 cities in 24 countries (EU members + UK, CH, NO, RS) joined by 109 corridors, split into
segments of at most 50 km. The UK is reached via the Channel Tunnel shuttle (`shuttle`
road class: the car rides a train, so only auxiliary load is drawn). Alpine and Apennine
crossings (Gotthard, Brenner, Tauern, Apennines, Pyrenees approach) are given a summit
elevation so the climb and the regenerative descent are represented.

Charging scenarios
  current  hub density and power follow each country's DEPLOYMENT TIER — dense in the
           Benelux/DACH/Nordics/France/UK, sparse in South-East Europe. The tier is a coarse
           stylisation of public charger statistics (e.g. the European Alternative Fuels
           Observatory); the hubs themselves are SYNTHETIC (seeded).
  afir     a stylised version of the EU Alternative Fuels Infrastructure Regulation
           (Reg. (EU) 2023/1804): every waypoint on a core motorway corridor (≤50 km apart, so
           at most 60 km between pools) carries a pool with ≥150 kW chargers and ≥4 ports.
           The AFIR targets are applied uniformly to EU *and* non-EU countries here, which is a
           simplification.

For a deployable product, replace the synthetic hubs with live data (`evroute.live`).
"""
from __future__ import annotations

import math

import numpy as np

from .network import DETOUR, REGIONS, Hub, Network, Node, Segment, finalize, haversine_km

# name: (lat, lon, elevation m, size 1=metro 2=large 3=other, ISO country)
EU_CITIES = {
    "Amsterdam": (52.3676, 4.9041, 0, 1, "NL"), "Rotterdam": (51.9244, 4.4777, 0, 1, "NL"),
    "Utrecht": (52.0907, 5.1214, 5, 2, "NL"), "Eindhoven": (51.4416, 5.4697, 17, 2, "NL"),
    "Brussels": (50.8503, 4.3517, 50, 1, "BE"), "Antwerp": (51.2194, 4.4025, 10, 2, "BE"),
    "Liège": (50.6326, 5.5797, 70, 3, "BE"), "Luxembourg": (49.6116, 6.1319, 300, 3, "LU"),
    "Berlin": (52.5200, 13.4050, 34, 1, "DE"), "Hamburg": (53.5511, 9.9937, 6, 1, "DE"),
    "Munich": (48.1351, 11.5820, 519, 1, "DE"), "Cologne": (50.9375, 6.9603, 53, 1, "DE"),
    "Frankfurt": (50.1109, 8.6821, 112, 1, "DE"), "Stuttgart": (48.7758, 9.1829, 245, 1, "DE"),
    "Hanover": (52.3759, 9.7320, 55, 2, "DE"), "Leipzig": (51.3397, 12.3731, 113, 2, "DE"),
    "Nuremberg": (49.4521, 11.0767, 309, 2, "DE"), "Dresden": (51.0504, 13.7373, 113, 2, "DE"),
    "Dortmund": (51.5136, 7.4653, 86, 2, "DE"), "Kassel": (51.3127, 9.4797, 167, 3, "DE"),
    "Copenhagen": (55.6761, 12.5683, 10, 1, "DK"), "Malmö": (55.6050, 13.0038, 12, 2, "SE"),
    "Gothenburg": (57.7089, 11.9746, 12, 2, "SE"), "Stockholm": (59.3293, 18.0686, 28, 1, "SE"),
    "Oslo": (59.9139, 10.7522, 23, 1, "NO"),
    "Paris": (48.8566, 2.3522, 35, 1, "FR"), "Lille": (50.6292, 3.0573, 20, 2, "FR"),
    "Calais": (50.9513, 1.8587, 5, 3, "FR"), "Lyon": (45.7640, 4.8357, 173, 1, "FR"),
    "Marseille": (43.2965, 5.3698, 12, 1, "FR"), "Nice": (43.7102, 7.2620, 10, 2, "FR"),
    "Bordeaux": (44.8378, -0.5792, 6, 1, "FR"), "Toulouse": (43.6047, 1.4442, 146, 2, "FR"),
    "Strasbourg": (48.5734, 7.7521, 142, 2, "FR"), "Nantes": (47.2184, -1.5536, 20, 2, "FR"),
    "Dijon": (47.3220, 5.0415, 245, 3, "FR"), "Montpellier": (43.6108, 3.8767, 27, 2, "FR"),
    "London": (51.5072, -0.1276, 11, 1, "UK"), "Folkestone": (51.0814, 1.1695, 30, 3, "UK"),
    "Birmingham": (52.4862, -1.8904, 140, 1, "UK"), "Manchester": (53.4808, -2.2426, 38, 1, "UK"),
    "Newcastle": (54.9783, -1.6178, 30, 2, "UK"), "Edinburgh": (55.9533, -3.1883, 47, 1, "UK"),
    "Glasgow": (55.8642, -4.2518, 40, 1, "UK"),
    "Zurich": (47.3769, 8.5417, 408, 1, "CH"), "Basel": (47.5596, 7.5886, 260, 2, "CH"),
    "Vienna": (48.2082, 16.3738, 190, 1, "AT"), "Salzburg": (47.8095, 13.0550, 424, 2, "AT"),
    "Innsbruck": (47.2692, 11.4041, 574, 2, "AT"),
    "Milan": (45.4642, 9.1900, 120, 1, "IT"), "Verona": (45.4384, 10.9916, 59, 2, "IT"),
    "Bologna": (44.4949, 11.3426, 54, 2, "IT"), "Florence": (43.7696, 11.2558, 50, 2, "IT"),
    "Rome": (41.9028, 12.4964, 21, 1, "IT"), "Naples": (40.8518, 14.2681, 17, 1, "IT"),
    "Genoa": (44.4056, 8.9463, 20, 2, "IT"),
    "Barcelona": (41.3874, 2.1686, 12, 1, "ES"), "Madrid": (40.4168, -3.7038, 657, 1, "ES"),
    "Valencia": (39.4699, -0.3763, 15, 1, "ES"), "Zaragoza": (41.6488, -0.8891, 199, 2, "ES"),
    "Seville": (37.3891, -5.9845, 7, 1, "ES"), "Lisbon": (38.7223, -9.1393, 50, 1, "PT"),
    "Prague": (50.0755, 14.4378, 235, 1, "CZ"), "Brno": (49.1951, 16.6068, 237, 2, "CZ"),
    "Warsaw": (52.2297, 21.0122, 100, 1, "PL"), "Poznań": (52.4064, 16.9252, 60, 2, "PL"),
    "Kraków": (50.0647, 19.9450, 219, 2, "PL"), "Wrocław": (51.1079, 17.0385, 111, 2, "PL"),
    "Bratislava": (48.1486, 17.1077, 140, 2, "SK"), "Budapest": (47.4979, 19.0402, 105, 1, "HU"),
    "Ljubljana": (46.0569, 14.5058, 295, 2, "SI"), "Zagreb": (45.8150, 15.9819, 158, 2, "HR"),
    "Belgrade": (44.7866, 20.4489, 117, 1, "RS"), "Timișoara": (45.7489, 21.2087, 90, 2, "RO"),
    "Bucharest": (44.4268, 26.1025, 70, 1, "RO"), "Sofia": (42.6977, 23.3219, 550, 1, "BG"),
    "Thessaloniki": (40.6401, 22.9444, 10, 2, "GR"), "Athens": (37.9838, 23.7275, 70, 1, "GR"),
}

# (A, B, road class, roughness m/km, options) — options: detour (overrides class factor), peak (summit m)
EU_CORRIDORS = [
    ("Amsterdam", "Utrecht", "motorway", 0.5, {}), ("Amsterdam", "Rotterdam", "motorway", 0.5, {}),
    ("Rotterdam", "Utrecht", "motorway", 0.5, {}), ("Rotterdam", "Antwerp", "motorway", 0.5, {}),
    ("Utrecht", "Eindhoven", "motorway", 0.5, {}), ("Eindhoven", "Liège", "motorway", 1.5, {}),
    ("Eindhoven", "Dortmund", "motorway", 1, {}), ("Antwerp", "Brussels", "motorway", 0.5, {}),
    ("Brussels", "Liège", "motorway", 2, {}), ("Brussels", "Lille", "motorway", 1, {}),
    ("Liège", "Cologne", "motorway", 3, {}), ("Liège", "Luxembourg", "motorway", 5, {}),
    ("Luxembourg", "Strasbourg", "motorway", 3, {}),
    ("Cologne", "Dortmund", "motorway", 2, {}), ("Cologne", "Frankfurt", "motorway", 5, {}),
    ("Dortmund", "Hanover", "motorway", 2, {}), ("Hanover", "Hamburg", "motorway", 1, {}),
    ("Hanover", "Berlin", "motorway", 1, {}), ("Hanover", "Kassel", "motorway", 5, {}),
    ("Kassel", "Frankfurt", "motorway", 5, {}), ("Frankfurt", "Stuttgart", "motorway", 4, {}),
    ("Frankfurt", "Nuremberg", "motorway", 4, {}), ("Nuremberg", "Munich", "motorway", 3, {}),
    ("Stuttgart", "Munich", "motorway", 4, {}), ("Berlin", "Leipzig", "motorway", 1, {}),
    ("Leipzig", "Nuremberg", "motorway", 4, {"peak": 600}), ("Berlin", "Hamburg", "motorway", 1, {}),
    ("Leipzig", "Dresden", "motorway", 2, {}), ("Dresden", "Prague", "motorway", 6, {"peak": 600}),
    ("Berlin", "Poznań", "motorway", 1, {}), ("Hamburg", "Copenhagen", "motorway", 1, {"detour": 1.55}),
    ("Stuttgart", "Strasbourg", "motorway", 4, {}), ("Stuttgart", "Zurich", "motorway", 5, {}),
    ("Frankfurt", "Basel", "motorway", 2, {}), ("Munich", "Salzburg", "motorway", 3, {}),
    ("Munich", "Innsbruck", "motorway", 4, {}),
    ("Copenhagen", "Malmö", "motorway", 0.5, {}), ("Malmö", "Gothenburg", "motorway", 2, {}),
    ("Gothenburg", "Oslo", "motorway", 4, {}), ("Malmö", "Stockholm", "motorway", 3, {}),
    ("Stockholm", "Oslo", "trunk", 4, {}),
    ("Paris", "Lille", "motorway", 1, {}), ("Lille", "Calais", "motorway", 1, {}),
    ("Paris", "Strasbourg", "motorway", 3, {}), ("Paris", "Dijon", "motorway", 3, {}),
    ("Dijon", "Lyon", "motorway", 2, {}), ("Lyon", "Marseille", "motorway", 2, {}),
    ("Marseille", "Nice", "motorway", 6, {}), ("Nice", "Genoa", "motorway", 12, {}),
    ("Paris", "Bordeaux", "motorway", 2, {}), ("Paris", "Nantes", "motorway", 2, {}),
    ("Nantes", "Bordeaux", "motorway", 1.5, {}), ("Bordeaux", "Toulouse", "motorway", 2, {}),
    ("Toulouse", "Montpellier", "motorway", 2, {}), ("Montpellier", "Marseille", "motorway", 2, {}),
    ("Montpellier", "Barcelona", "motorway", 4, {"peak": 300}), ("Dijon", "Basel", "motorway", 3, {}),
    ("Strasbourg", "Basel", "motorway", 1, {}), ("Bordeaux", "Madrid", "motorway", 6, {"detour": 1.32, "peak": 1000}),
    ("Lyon", "Milan", "motorway", 10, {"peak": 1300, "detour": 1.30}),
    ("Calais", "Folkestone", "shuttle", 0, {}), ("Folkestone", "London", "motorway", 2, {}),
    ("London", "Birmingham", "motorway", 2, {}), ("Birmingham", "Manchester", "motorway", 2, {}),
    ("Manchester", "Glasgow", "motorway", 6, {"peak": 320}), ("Glasgow", "Edinburgh", "motorway", 2, {}),
    ("Edinburgh", "Newcastle", "trunk", 5, {}), ("Newcastle", "Manchester", "motorway", 4, {"detour": 1.40, "peak": 350}),
    ("Basel", "Zurich", "motorway", 4, {}), ("Zurich", "Milan", "motorway", 8, {"peak": 1150, "detour": 1.30}),
    ("Salzburg", "Vienna", "motorway", 3, {}), ("Innsbruck", "Verona", "motorway", 6, {"peak": 1370, "detour": 1.25}),
    ("Salzburg", "Ljubljana", "motorway", 8, {"peak": 1340, "detour": 1.35}),
    ("Vienna", "Bratislava", "motorway", 1, {}), ("Vienna", "Brno", "motorway", 2, {}),
    ("Brno", "Prague", "motorway", 4, {}), ("Vienna", "Budapest", "motorway", 1, {}),
    ("Bratislava", "Budapest", "motorway", 1, {}), ("Brno", "Kraków", "motorway", 4, {}),
    ("Milan", "Verona", "motorway", 1, {}), ("Verona", "Bologna", "motorway", 1, {}),
    ("Milan", "Bologna", "motorway", 1, {}), ("Bologna", "Florence", "motorway", 10, {"peak": 700}),
    ("Florence", "Rome", "motorway", 5, {}), ("Rome", "Naples", "motorway", 4, {}),
    ("Milan", "Genoa", "motorway", 8, {"peak": 500}), ("Verona", "Ljubljana", "motorway", 3, {"detour": 1.30}),
    ("Ljubljana", "Zagreb", "motorway", 4, {}), ("Zagreb", "Budapest", "motorway", 3, {}),
    ("Zagreb", "Belgrade", "motorway", 1, {}), ("Budapest", "Belgrade", "motorway", 1, {}),
    ("Belgrade", "Sofia", "motorway", 6, {"peak": 800}), ("Sofia", "Thessaloniki", "trunk", 7, {"peak": 700}),
    ("Thessaloniki", "Athens", "motorway", 6, {}), ("Budapest", "Timișoara", "motorway", 1, {}),
    ("Timișoara", "Bucharest", "trunk", 7, {"peak": 700}), ("Bucharest", "Sofia", "trunk", 3, {}),
    ("Kraków", "Warsaw", "motorway", 2, {}), ("Warsaw", "Poznań", "motorway", 1, {}),
    ("Poznań", "Wrocław", "motorway", 1, {}), ("Wrocław", "Kraków", "motorway", 2, {}),
    ("Wrocław", "Dresden", "motorway", 2, {}),
    ("Barcelona", "Zaragoza", "motorway", 3, {}), ("Zaragoza", "Madrid", "motorway", 4, {"peak": 1150}),
    ("Barcelona", "Valencia", "motorway", 2, {}), ("Valencia", "Madrid", "motorway", 5, {"peak": 1000}),
    ("Madrid", "Seville", "motorway", 6, {"peak": 800}), ("Madrid", "Lisbon", "motorway", 3, {}),
    ("Seville", "Lisbon", "motorway", 3, {}),
]

# Deployment tiers (stylised): density of motorway hubs and their power
TIER = {**{c: 1 for c in ("NL", "BE", "LU", "DE", "DK", "SE", "NO", "CH", "AT", "FR", "UK")},
        **{c: 2 for c in ("IT", "ES", "PT", "CZ", "SI")},
        **{c: 3 for c in ("PL", "SK", "HU", "HR", "GR")},
        **{c: 4 for c in ("RO", "BG", "RS")}}
TIER_HUB_P = {1: 0.80, 2: 0.55, 3: 0.35, 4: 0.18}
TIER_POWER = {1: [150, 150, 300, 300], 2: [50, 150, 150, 300], 3: [50, 50, 150], 4: [50, 50, 100]}
TIER_PORTS = {1: (4, 13), 2: (2, 7), 3: (1, 5), 4: (1, 3)}
COUNTRY_NAMES = {"NL": "Netherlands", "BE": "Belgium", "LU": "Luxembourg", "DE": "Germany", "DK": "Denmark",
                 "SE": "Sweden", "NO": "Norway", "CH": "Switzerland", "AT": "Austria", "FR": "France",
                 "UK": "United Kingdom", "IT": "Italy", "ES": "Spain", "PT": "Portugal", "CZ": "Czechia",
                 "SI": "Slovenia", "PL": "Poland", "SK": "Slovakia", "HU": "Hungary", "HR": "Croatia",
                 "GR": "Greece", "RO": "Romania", "BG": "Bulgaria", "RS": "Serbia"}
# climate zone of each country for the trip-temperature model
ZONE = {**{c: "nordic" for c in ("SE", "NO", "DK")},
        **{c: "med" for c in ("IT", "ES", "PT", "GR")},
        **{c: "atlantic" for c in ("UK", "NL", "BE", "FR", "LU")}}


def _hub(rng, tier, city_size=None) -> Hub:
    lo, hi = TIER_PORTS[tier]
    if city_size == 1:
        lo, hi = lo + 2, hi + 4
    return Hub(power_kw=float(rng.choice(TIER_POWER[tier])), ports=int(rng.integers(lo, hi)),
               price_rs_kwh=float(round(rng.uniform(0.45, 0.79), 2)),
               busy=float(rng.uniform(0.5, 1.2) if city_size == 1 else rng.uniform(0.2, 0.8)))


def build_europe(seed: int = 11, scenario: str = "current", max_seg_km: float = 50.0) -> Network:
    """Build the pan-European network. `scenario` ∈ {"current", "afir"}; both share the same seed,
    so the AFIR network is the current one plus upgrades (a clean policy counterfactual)."""
    rng = np.random.default_rng(seed)
    nodes: list[Node] = []
    country: dict[int, str] = {}
    names = list(EU_CITIES)
    for name, (lat, lon, el, size, cc) in EU_CITIES.items():
        nodes.append(Node(len(nodes), name, lat, lon, el, True, _hub(rng, TIER[cc], size)))
        country[nodes[-1].id] = cc
    segs: list[Segment] = []
    core_waypoints: list[int] = []
    for a_name, b_name, road, rough, opt in EU_CORRIDORS:
        A, B = nodes[names.index(a_name)], nodes[names.index(b_name)]
        road_km = haversine_km(A.lat, A.lon, B.lat, B.lon) * opt.get("detour", DETOUR[road])
        k = max(1, math.ceil(road_km / max_seg_km))
        chain = [A.id]
        bend = rng.normal(0, 0.05)
        peak = opt.get("peak")
        for j in range(1, k):
            f = j / k
            lat = A.lat + f * (B.lat - A.lat) + bend * math.sin(math.pi * f) * (B.lon - A.lon)
            lon = A.lon + f * (B.lon - A.lon) - bend * math.sin(math.pi * f) * (B.lat - A.lat)
            base = A.elev + f * (B.elev - A.elev)
            if peak:
                base += max(0.0, peak - max(A.elev, B.elev)) * math.sin(math.pi * f) ** 1.5
            elev = max(0.0, base + rng.normal(0, rough * 6))
            cc = country[A.id] if f < 0.5 else country[B.id]
            tier = TIER[cc]
            hub = _hub(rng, tier) if (road != "shuttle" and rng.uniform() < TIER_HUB_P[tier]) else None
            nm = f"{a_name}–{b_name} km {round(f * road_km)}"
            nodes.append(Node(len(nodes), nm, lat, lon, elev, False, hub))
            country[nodes[-1].id] = cc
            if road == "motorway":
                core_waypoints.append(nodes[-1].id)
            chain.append(nodes[-1].id)
        chain.append(B.id)
        seg_km = road_km / k
        for u, w in zip(chain[:-1], chain[1:]):
            dh = nodes[w].elev - nodes[u].elev
            rough_m = rough * seg_km * rng.uniform(0.6, 1.4)
            for x, y, sgn in ((u, w, 1), (w, u, -1)):
                d = sgn * dh
                segs.append(Segment(x, y, seg_km, road, max(d, 0) + rough_m / 2, max(-d, 0) + rough_m / 2,
                                    (nodes[u].elev + nodes[w].elev) / 2, f"{a_name}–{b_name}"))
    if scenario == "afir":
        up = np.random.default_rng(seed + 1000)
        for nid in core_waypoints:
            n = nodes[nid]
            if n.hub is None:
                n.hub = Hub(power_kw=150.0, ports=4, price_rs_kwh=float(round(up.uniform(0.49, 0.75), 2)),
                            busy=float(up.uniform(0.2, 0.6)))
            else:
                n.hub.power_kw = max(n.hub.power_kw, 150.0)
                n.hub.ports = max(n.hub.ports, 4)
    elif scenario != "current":
        raise ValueError(scenario)
    return finalize(nodes, segs, region=REGIONS["eu"], country=country, scenario=scenario)


def build_region(region: str = "in", scenario: str = "current") -> Network:
    if region == "eu":
        return build_europe(scenario=scenario)
    from .network import build_network

    return build_network()
