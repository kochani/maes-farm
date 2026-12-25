"""STEP 7 - summary table (CSV + LaTeX) and figures, only from saved results."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("results_raw.csv")
base = df[df.method == "threshold"].set_index("seed").water_m3
df["saving_pct"] = [100*(1 - r.water_m3/base[r.seed]) for r in df.itertuples()]
cols = ["water_m3","saving_pct","yield_proxy","stress_days","pump_batt_wh","cloud_pct","min_soc","unmet_wh"]
def ci(x): return stats.t.ppf(0.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
g = df.groupby("method", sort=False)[cols]
mean, half = g.mean(), g.agg(ci)
table = mean.round(1).astype(str) + " +/- " + half.round(1).astype(str)
table.to_csv("table_summary.csv"); print(table.T.to_string())
open("table_summary.tex","w").write(table.T.to_latex().replace("+/-", r"$\pm$").replace("_", r"\_"))

s = json.load(open("series_seed0.json"))
def fig(name, xlabel, ylabel, get):
    plt.figure(figsize=(7, 3.5))
    for m, v in s.items():
        x, y = get(v); plt.plot(x, y, label=m)
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.legend(); plt.tight_layout()
    plt.savefig(name, dpi=300); plt.close()
day = lambda v, i: [d[i] for d in v["daily"]]
fig("fig_water.png", "Day", "Cumulative water (m3)", lambda v: (day(v,0), day(v,3)))
fig("fig_depletion.png", "Day", "Root-zone depletion (mm)", lambda v: (day(v,0), day(v,2)))
fig("fig_soc.png", "Hour (days 90-92)", "Battery SoC (%)",
    lambda v: (range(72), [100*x for x in v["soc"][90*24:93*24]]))
