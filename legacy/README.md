# Legacy v1

The original project: a Random Forest that predicts remaining battery from distance, speed,
temperature and starting charge; Haversine (straight-line) distances between 7 cities; and a
nearest-station lookup. It needs `datasets/ev_data.csv`, `datasets/charging_stations.csv` and
`templates/index.html`, which are not included in the repository.

v2 (`evroute/`) reproduces this model as the `legacy_rf` baseline (`energy_model.LegacyRF`), so
the paper can compare the improvement directly. `network.load_stations_csv()` reads the v1
station CSV format.
