# EVRoute — risk-calibrated EV trip & fleet planning for Europe and India

**v3.0, commercial + research edition.** Earlier versions: v2 (India research edition) is described in `paper/main_india.tex`; the original v1 code is in [`legacy/`](legacy/).

Route planners usually treat predicted battery use as exact. A plan that looks fine on paper can strand a driver once winter heating, a cold battery, payload, wind or heat change the real consumption. **EVRoute plans the route, the chargers and how much to charge so that the chance of dropping below a 10 % reserve stays at a level you choose (α)**, and it checks every plan by driving it 200 times in a stochastic simulator.

| For | What you get |
|---|---|
| **Drivers (B2C)** | Web/mobile app (installable PWA): Europe 🇪🇺 + India 🇮🇳; 20 EVs (cars, vans, scooters); winter/heat aware; live roads + chargers + weather; saved trips, GPX, sharing; EN/DE/NL/FR/HI |
| **Fleets (B2B)** | Vehicles, jobs, **optimal dispatch** (Hungarian assignment) using only routes that meet the risk target; empty-run km, lateness and stranding risk per job; API keys |
| **Developers** | REST API with OpenAPI docs at `/docs`, per-key rate limits and quotas |
| **Researchers** | Reproducible experiments → paper numbers, figures and two LaTeX papers (`paper/`) |

## The method (what is new)
1. **Cross-climate physics-informed energy model.** Gradient boosting learns the residual of a vehicle-dynamics model with heat-pump vs. resistive heating, cold-battery capacity, battery heating, cold DC-charging derate (with and without preconditioning), and Indian heat.
2. **Trip-level Mondrian conformal calibration** by *vehicle class × forecast-temperature band*. You get a guaranteed-coverage safety factor per group, for example vans in winter, not just on average.
3. **Risk-calibrated label-setting optimiser** over route, chargers and charge amounts (CC-CV curve, Erlang-C queues, tariffs), plus **online adaptation** during the trip.
4. **India → Europe transfer.** A physics-informed model trained in India transfers. Its calibration does not, but **25 European trips** restore it.
5. **Pan-European case study.** 78 cities, 24 countries, TEN-T corridors, Channel Tunnel; *today* vs. the *EU AFIR* charging law; winter vs. summer; cars and vans.

## Key results (synthetic data; `python -m evroute experiments`)
**Europe, winter, today's network** (40 city pairs, 300–1600 km × 30 simulated executions)

| Method | Stranded | Below 10 % reserve | Extra time |
|---|---|---|---|
| Deterministic optimum | 20.6 % | 56.2 % | baseline |
| **Risk-calibrated α = 0.05** | **0.46 %** | 8.3 % | +8.9 % |
| **Risk α = 0.2 + online learning** | **0.46 %** | 10.5 % | **+4.5 %** |
| Risk α = 0.05, *without* temperature-band calibration | 1.2 % | 11.0 % | +7.5 % |

- **AFIR:** every city pair becomes plannable in winter (100 % vs 90 %). Romania, Bulgaria, Greece and Serbia go from ~0–3 % safely connected city pairs to 50–99 %.
- **Energy models under shift:** for vans unseen in training, pure ML is biased by −42.5 %, ours by −2.2 %. Trained in India and applied to Europe: −26.8 % for pure ML, −1.1 % for ours.
- **Calibration transfer:** India-calibrated factors cover 87.2 % of European trips at a 95 % target; 25 European trips → 95.8 %; 400 → 94.5 % (much more stable).
- **India:** car stranding goes from 6.6 % (deterministic) to 0.2 % (α = 0.05); scooter stranding from 17.3 % to 2.2 %.

**All charging hubs, elevations and driving data are synthetic** (stylised on public specifications); the live mode uses real roads and chargers. See *Limitations* in the paper.

![seasons](paper/figures/fig_eu_seasons.png)

## Quick start (Python 3.10+; Windows, macOS, Linux)
```bash
git clone https://github.com/parthtiwari0704-creator/AI-EV-route-planner
cd AI-EV-route-planner
python -m venv .venv
# Windows:  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
# mac/Linux: .venv/bin/python -m pip install -r requirements.txt
python -m evroute train            # ~1 min: trains the production model (India + Europe)
python -m evroute serve            # app at http://127.0.0.1:8000  (API docs: /docs)
```
On Windows, if `python` opens the Microsoft Store, use `py -3.11 -m venv .venv` and run everything with `.\.venv\Scripts\python.exe -m evroute …`.

```bash
python -m evroute plan Amsterdam Munich --region eu --vehicle idthree --temp -3
python -m evroute plan Paris London --region eu --vehicle zoe --temp 0 --scenario afir
python -m evroute plan Delhi Lucknow --vehicle nexon --temp 34
python -m evroute experiments      # ~12 min: every experiment, figures, paper numbers
pytest -q                          # 21 tests
```

### Live data (real roads, chargers, weather)
Copy `.env.example` to `.env` and set `EVROUTE_OCM_KEY` (a free Open Charge Map key), then choose **Live roads + chargers** in the app, or add `--live` on the CLI. If a live service fails, EVRoute falls back to the built-in network and tells you so. **Before commercial use**, read [`docs/COMMERCIAL.md`](docs/COMMERCIAL.md): the public OSRM demo server and Open-Meteo's free tier are not licensed for commercial use.

### Deploy
`docker compose up -d` runs EVRoute together with a self-hosted OSRM router (see the comments in `docker-compose.yml`).

## Repository layout
```
evroute/
  vehicles.py     20 vehicles: Indian cars/scooters, European cars (heat pump, preconditioning), vans, L3e scooter
  physics.py      dynamics + heat pump COP, cold capacity, battery heating, cold charging, Channel-Tunnel shuttle
  network.py      Indian network; region specs (currency, tariffs, value of time)
  europe.py       pan-European network, deployment tiers, AFIR scenario
  simulator.py    stochastic ground truth incl. winter road state, pack temperature, payload
  energy_model.py physics-informed hybrid + baselines; Mondrian trip-level conformal (class × temperature band)
  planner.py      risk-calibrated label-setting (+ comfort penalty per stop for the app)
  evaluate.py     Monte Carlo execution, online adaptation, coverage, charger siting
  study_eu.py     European experiments, India → Europe transfer
  live.py         OSRM / Open Charge Map / Open-Meteo / Nominatim adapters with cache + fallback
  service.py      planning service, fleet dispatch (Hungarian)
  store.py        accounts, orgs, plans/quotas, API keys, trips, fleet, GDPR export/erase (SQLite)
  api.py          REST API;  static/ = PWA web app (driver, fleet, research, pricing, account)
paper/            main.tex (international paper), main_india.tex, figures, results_macros.tex
docs/             COMMERCIAL.md, PUBLISHING.md, CONTRIBUTION_SUMMARY.md
```

## Licence & credits
MIT licence. Map data © OpenStreetMap contributors (ODbL). Live data: OSRM, Open Charge Map (mixed licences), Open-Meteo (CC BY 4.0). Vehicle parameters are approximate public specifications. Check them against official data sheets before quoting them.
