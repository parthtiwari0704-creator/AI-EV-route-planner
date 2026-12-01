# EVRoute-India — risk-calibrated EV route & charging planner

**v2.0, research edition.** The original version (a Random Forest battery predictor and Haversine distances between 7 cities) is kept in [`legacy/`](legacy/).

It supports **cars and electric two-wheelers** (Ather 450X, Ola S1 Pro, TVS iQube). Scooters are kept off expressways, capped at their cruising speed, and can top up from ordinary 15 A sockets at dhabas and petrol pumps.

Existing EV route planners treat predicted energy use as exact. A plan that is optimal on paper can leave a driver stranded when the driving style, payload, wind or heat differ from what was assumed. EVRoute-India plans routes **and** charging stops so that the risk of running below a 10 % reserve is controlled at a level you choose (α). It does this with:

1. a **physics-informed energy model**: gradient boosting learns the residual of a vehicle-dynamics model, so physics carries extrapolation and ML adds corrections;
2. **trip-level conformal calibration**: a distribution-free inflation factor with a finite-sample coverage guarantee that accounts for errors being correlated along a trip;
3. a **risk-calibrated label-setting optimiser**: it chooses the route, charging hubs and *how much to charge*, using a CC-CV charging curve, Erlang-C queue waits and time-of-day prices;
4. **online adaptation**: the safety margin shrinks as the trip reveals its real consumption;
5. a **charging-desert analysis**: which city pairs are safely reachable, and where new hubs help most.

## Results (synthetic Indian highway network; each plan executed 50× in a stochastic simulator)

**Cars** (60 city pairs, 150–1300 km)

| Method | Stranded | Below 10 % reserve | Extra time |
|---|---|---|---|
| Naive (shortest route, charge to full when low; v1-style) | 16.8 % | 45.9 % | +7.9 % |
| Deterministic optimum | 4.9 % | 31.9 % | baseline |
| **Risk-aware α = 0.05** | **0.5 %** | **3.6 %** (target ≤ 5 %) | +2.8 % |
| **Risk-aware α = 0.2 + online learning** | **0.1 %** | 2.1 % | +1.6 % |

**Electric scooters** (30 city pairs, 50–250 km, no expressways, 15 A socket top-ups allowed)

| Method | Stranded | Below 10 % reserve | Extra time |
|---|---|---|---|
| Deterministic optimum | 16.8 % | 38.3 % | baseline |
| **Risk-aware α = 0.05** | **0.9 %** | 3.4 % | +31 % (slow socket charging) |
| **Risk-aware α = 0.2 + online learning** | **1.5 %** | 9.2 % | +11 % |

- **Separate calibration matters for scooters.** At a 95 % target, pooling scooters with cars gives only 90.6 % coverage; calibrating each class separately (Mondrian) gives 95.8 %. Cars get tighter, still-valid margins (93.4 % instead of an over-cautious 99 %).
- **The energy model generalises better:** under unseen terrain and unseen vehicles, the physics-informed model has −0.5 % and −0.5 % bias, versus −5.3 % and −10.5 % for the original Random Forest.
- **Charging deserts:** a 24-kWh car can safely connect 74 % of city pairs at α = 0.05, and five greedily placed hubs raise this to 100 %. With socket charging, a 3.7-kWh scooter reaches 100 %, but a 2.6-kWh scooter only 9 %, because some hilly 45-km segments exceed its safe range.

Numbers come from `python -m evroute experiments` and change slightly with the random seed. **All data is synthetic** (see Limitations).

![trade-off](paper/figures/fig_tradeoff.png)

## Quick start (Python 3.10+; Windows, macOS or Linux)

```bash
git clone https://github.com/parthtiwari0704-creator/AI-EV-route-planner
cd AI-EV-route-planner
python -m venv .venv
.venv\Scripts\activate              # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m evroute experiments        # ~70 s: data, models, Monte Carlo study, figures, paper numbers
python -m evroute serve              # web planner at http://127.0.0.1:8000
```

Command-line planning:
```bash
python -m evroute plan Delhi Lucknow --vehicle nexon --soc 0.9 --temp 34 --hour 7 --alpha 0.05
```

Tests: `pytest -q` (12 tests, covering two-wheeler rules, physics sanity, network integrity, calibration coverage, the reserve constraint, risk reduction and the API).

## Web planner
- An interactive map (OpenStreetMap via Leaflet; an offline fallback map is used when there is no internet).
- Choose origin, destination, vehicle, starting charge, temperature, departure hour, value of time and risk α.
- See the route, each charging stop (hub, kW, SOC in → out, queue, charge time, ₹), and the SOC profile with its conformal safety band.
- Each plan is **driven 200 times in the stochastic simulator**, and the stranding risk is compared across all four methods.
- A *Research results* tab shows every table and figure from the study.

## Repository layout
```
evroute/
  vehicles.py      5 cars + 3 electric scooters (approximate specs)
  physics.py       vehicle-dynamics energy model, HVAC, CC-CV charging curve
  network.py       43-city highway network, elevation, charging hubs; real-data loaders
  simulator.py     stochastic ground truth (driver, wind, payload, traffic, unmodelled losses)
  energy_model.py  original RF, physics, pure GBM, physics-informed hybrid; trip-level conformal
  queueing.py      Erlang-C waiting, time-of-day tariff
  planner.py       risk-calibrated label-setting, deterministic and naive baselines
  evaluate.py      Monte Carlo execution, online adaptation, coverage and hub siting
  pipeline.py      runs everything → artifacts/, paper/figures/, paper/results_macros.tex
  api.py, static/  FastAPI + Leaflet web planner
paper/             LaTeX draft (main.tex, references.bib, auto-generated numbers and figures)
docs/PUBLISHING.md how to turn this into a published, Google-Scholar-indexed paper
legacy/            the original v1 code
```

## Limitations (state these in any publication)
- City coordinates and elevations are approximate public values. Road lengths use great-circle distance × a detour factor. Intermediate elevations, highway hubs and all driving data are **synthetic**.
- Vehicle parameters are approximate public specifications, not manufacturer-certified data.
- The coverage guarantee assumes exchangeable trips and is approximate for planned legs; it is checked empirically.
- Before publishing field claims, validate on real data: OpenStreetMap + SRTM elevation (`network.load_osm_network`), a real charger list (`network.load_stations_csv`, which accepts the v1 CSV format), and real consumption logs such as the public Vehicle Energy Dataset (VED).

## License
MIT. See [LICENSE](LICENSE).
