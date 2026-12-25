"""STEP 6 - run all methods over all seeds, save raw results."""
import csv, json
import numpy as np
import config as C
from simulation import simulate

rows, series = [], {}
for method in ("threshold", "solar", "maes", "oracle"):
    for seed in C.SEEDS:
        r = simulate(method, seed)
        rows.append(dict(method=method, seed=seed, water_m3=r["water_m3"],
            yield_proxy=100*r["eta"]/r["etc"], stress_days=r["stress_days"],
            pump_batt_wh=r["pump_batt_wh"], cloud_pct=100*np.mean(r["share"]),
            min_soc=100*min(r["soc"]), unmet_wh=r["unmet_wh"], drain_mm=r["drain"]))
        if seed == 0:
            series[method] = dict(soc=r["soc"], daily=r["daily"])
        print(method, seed, f'{r["water_m3"]:.1f} m3', flush=True)
with open("results_raw.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
json.dump(series, open("series_seed0.json", "w"))
