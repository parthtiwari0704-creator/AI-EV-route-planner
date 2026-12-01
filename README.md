# EVRoute-India — risk-calibrated EV route & charging planner

**v2.0, research edition.** The original version (a Random Forest battery predictor and Haversine distances between 7 cities) is kept in [`legacy/`](legacy/).

Existing EV route planners treat predicted energy use as exact. A plan that is optimal on paper can leave a driver stranded when the driving style, payload, wind or heat differ from what was assumed. EVRoute-India plans routes **and** charging stops so that the risk of running below a 10 % reserve is controlled at a level you choose (α). It does this with:

1. a **physics-informed energy model**: gradient boosting learns the residual of a vehicle-dynamics model, so physics carries extrapolation and ML adds corrections;
2. **trip-level conformal calibration**: a distribution-free inflation factor with a finite-sample coverage guarantee that accounts for errors being correlated along a trip;
3. a **risk-calibrated label-setting optimiser**: it chooses the route, charging hubs and *how much to charge*, using a CC-CV charging curve, Erlang-C queue waits and time-of-day prices;
4. **online adaptation**: the safety margin shrinks as the trip reveals its real consumption;
5. a **charging-desert analysis**: which city pairs are safely reachable, and where new hubs help most.

## Results (synthetic Indian highway network, 60 city pairs × 50 simulated executions)

| Method | Stranded | Below 10 % reserve | Extra time |
|---|---|---|---|
| Naive (shortest route, charge to full when low; v1-style) | 11.8 % | 32.6 % | +4.3 % (and 35 % of trips get no plan at all) |
| Deterministic optimum | 8.3 % | 39.9 % | baseline |
| **Risk-aware α = 0.05** | **0.43 %** | **4.9 %** (target 5 %) | +9.3 % |
| **Risk-aware α = 0.2 + online** | **0.49 %** | 6.5 % | +8.6 % |

- **The guarantee holds in simulation:** reserve violations track the target, at 19.0 / 10.0 / 4.9 % for α = 0.2 / 0.1 / 0.05.
- **The energy model generalises better:** under unseen terrain and unseen vehicles, the physics-informed model has −0.4 % and −0.7 % bias, versus −2.9 % and −9.3 % for the original Random Forest.
- **Charging deserts:** a 24-kWh car can safely connect only 16 % of city pairs at α = 0.05; adding 5 greedily placed hubs raises this to 31 %.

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

Tests: `pytest -q` (10 tests, covering physics sanity, network integrity, calibration coverage, the reserve constraint, risk reduction and the API).

## Web planner
- An interactive map (OpenStreetMap via Leaflet; an offline fallback map is used when there is no internet).
- Choose origin, destination, vehicle, starting charge, temperature, departure hour, value of time and risk α.
- See the route, each charging stop (hub, kW, SOC in → out, queue, charge time, ₹), and the SOC profile with its conformal safety band.
- Each plan is **driven 200 times in the stochastic simulator**, and the stranding risk is compared across all four methods.
- A *Research results* tab shows every table and figure from the study.

## Repository layout
```
evroute/
  vehicles.py      5 Indian-market EV profiles (approximate specs)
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
