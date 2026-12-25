"""STEP 7b - numbers used in the Discussion: drainage, energy split, paired tests."""
import pandas as pd
from scipy import stats
import config as C

d = pd.read_csv("results_raw.csv")
m = d.groupby("method", sort=False).mean(numeric_only=True)
m["pump_total_wh"] = m.water_m3 * C.PUMP_W / C.PUMP_M3H
m["battery_share_pct"] = 100 * m.pump_batt_wh / m.pump_total_wh
print(m[["water_m3", "drain_mm", "pump_total_wh", "battery_share_pct"]].round(2).T.to_string())
p = d.pivot(index="seed", columns="method")
for col in ("water_m3", "pump_batt_wh", "stress_days"):
    x = p[col]["maes"] - p[col]["solar"]
    print(col, "MAES - solar:", round(x.mean(), 1), "| lower in", int((x < 0).sum()), "of", len(x),
          "seeds | Wilcoxon p =", round(stats.wilcoxon(x).pvalue, 3))
