"""STEP 3 - physics: crop, soil water balance, solar panel, battery."""
import numpy as np
import config as C

def kc(day):
    a, b, c, d = C.STAGES
    return float(np.interp(day, [0, a, a+b, a+b+c, a+b+c+d],
                 [C.KC_INI, C.KC_INI, C.KC_MID, C.KC_MID, C.KC_END]))

TAW = 1000 * (C.FC - C.WP) * C.ZR          # total available water, mm
RAW = C.P_DEPL * TAW                       # readily available water, mm

def stress(depletion):                     # FAO-56 eq. 84
    return 1.0 if depletion <= RAW else max(0.0, (TAW - depletion) / (TAW - RAW))

def solar_w(hour, sky):
    return C.PV_WP * C.PV_DERATE * sky * max(0.0, np.sin(np.pi * (hour - 6) / 12))

def pump_hours(depth_mm):
    return depth_mm * C.AREA_M2 / 1000 / C.DRIP_EFF / C.PUMP_M3H

class Battery:
    def __init__(self):
        self.wh, self.unmet = 0.7 * C.BATT_WH, 0.0
    @property
    def soc(self):
        return self.wh / C.BATT_WH
    def can_pump(self, solar, hours):
        need = max(0.0, C.PUMP_W + C.NODE_W - solar) * hours
        return self.wh - need >= C.SOC_MIN * C.BATT_WH
    def step(self, solar_wh, load_wh):
        net = solar_wh - load_wh
        self.wh += net * C.CHARGE_EFF if net > 0 else net
        if self.wh < 0:
            self.unmet -= self.wh
        self.wh = min(C.BATT_WH, max(0.0, self.wh))
