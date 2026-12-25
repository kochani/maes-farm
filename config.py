"""STEP 1 - every parameter in one place. Change values here only."""
SEEDS = range(10)
# Season: tomato, 120 days, planted 1 April
START_DOY, DAYS = 91, 120
LAT, ALT, WIND = 34.0, 1100.0, 2.0
# Soil and crop (sandy loam; FAO-56 ranges - confirm with site data)
FC, WP, ZR, P_DEPL = 0.23, 0.10, 0.70, 0.40
KC_INI, KC_MID, KC_END = 0.60, 1.15, 0.80
STAGES = (30, 40, 30, 20)            # assumed stage lengths, days
# Irrigation
AREA_M2, PUMP_M3H, DRIP_EFF = 500.0, 3.0, 0.90
PUMP_W = 1000 * 9.81 * (PUMP_M3H / 3600) * 20 / 0.70    # about 233 W
MAX_DEPTH_MM = 25.0
# Energy (design assumptions)
PV_WP, PV_DERATE = 400.0, 0.80
BATT_WH, SOC_MIN, CHARGE_EFF = 300.0, 0.20, 0.95
NODE_W = 4.0
# Inference. ACC_* are PLACEHOLDERS until train_classifier.py has been run
IMAGES_PER_DAY, E_UPLOAD_WH, E_LOCAL_WH = 96, 0.40, 0.00001
ACC_LOCAL, ACC_CLOUD = 0.90, 0.95
# Optimiser
POP, GEN = 40, 25
W_DEFICIT, W_ENERGY, W_ACC = 1.0, 0.005, 50.0

# Use measured accuracies if the classifier step has produced them
import json, os
if os.path.exists("accuracy.json"):
    _a = json.load(open("accuracy.json"))
    ACC_LOCAL, ACC_CLOUD = _a["local_int8"], _a["cloud"]
