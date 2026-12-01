"""EVRoute-India — uncertainty-aware route and charging planning for electric vehicles.

  vehicles       vehicle parameter profiles (approximate public specifications)
  physics        longitudinal-dynamics energy model, HVAC load, CC-CV charging curve
  network        Indian intercity highway network with elevation and charging stations
  simulator      stochastic ground-truth trip simulator (driver, wind, traffic, unmodelled losses)
  energy_model   baselines (original RF, physics, pure ML) and the physics-informed hybrid with
                 conformalised quantiles
  queueing       Erlang-C charger waiting times and time-of-day tariffs
  planner        risk-aware label-setting route + charging optimisation and baselines
  evaluate       Monte Carlo execution of plans; stranding probability, time, cost
"""
__version__ = "2.0.0"
