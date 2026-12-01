"""EVRoute — risk-calibrated EV route and charging planning for India and Europe.

  vehicles       vehicle profiles: Indian cars & scooters, European cars, vans and an L3e scooter
  physics        longitudinal dynamics, heat-pump/resistive heating, cold-battery capacity and charging
  network        Indian intercity network; region specs (currency, tariffs, value of time)
  europe         pan-European TEN-T motorway network, deployment tiers, AFIR scenario
  simulator      stochastic ground-truth trips (driver, wind, payload, winter road state, …)
  energy_model   baselines and the physics-informed hybrid; Mondrian trip-level conformal calibration
  queueing       Erlang-C charger waiting times
  planner        risk-calibrated label-setting route + charging optimisation and baselines
  evaluate       Monte Carlo execution of plans, coverage / charging deserts, charger siting
  study_eu       European case study and India → Europe transfer experiments
  live           live roads (OSRM), chargers (Open Charge Map), weather & elevation (Open-Meteo)
  service        planning & fleet-dispatch service layer
  store          accounts, organisations, API keys, saved trips, fleet data (SQLite, GDPR export/erase)
  api            REST API + web app
"""
__version__ = "3.0.0"
