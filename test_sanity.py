"""STEP 0/8 - run before trusting any number: python3 test_sanity.py"""
import config as C, models as M
from simulation import simulate

assert C.PV_WP * C.PV_DERATE > C.PUMP_W + C.NODE_W, "panel cannot run the pump"
assert C.WP < C.FC and M.RAW < M.TAW
for method in ("threshold", "solar", "maes"):
    r = simulate(method, 0)
    irrig = r["water_m3"] * C.DRIP_EFF * 1000 / C.AREA_M2
    end = r["dep0"] + r["eta"] - r["rain"] - irrig + r["drain"]
    assert abs(end - r["dep_end"]) < 1e-6, ("water balance broken", end, r["dep_end"])
    assert r["water_m3"] <= C.PUMP_M3H * 24 * C.DAYS
    print(method, "OK")
