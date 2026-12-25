"""STEP 5 - the six agents as SimPy processes sharing a blackboard (1 h step)."""
import numpy as np
import simpy
import config as C
import models as M
from climate import make_season
from optimizer import plan_day

def simulate(method, seed):
    """method: 'threshold' (B1), 'solar' (B2: same rule, pump from 10:00), 'maes', or 'oracle' (B3: perfect forecast and state)."""
    wx = make_season(seed)
    rng = np.random.default_rng(1000 + seed)
    env, bb = simpy.Environment(), {}
    batt = M.Battery()
    s = dict(dep=0.3 * M.RAW, remaining=0.0, start=6, share=1.0, refill=False)
    log = dict(dep0=s["dep"], pump_batt_wh=0.0, water_m3=0.0, rain=0.0, drain=0.0, eta=0.0, etc=0.0, stress_days=0,
               share=[], power=[], soc=[], daily=[])

    def weather_agent():
        for i, d in enumerate(wx):
            err = 1.0 if method == "oracle" else rng.normal(1, 0.10)
            rain_fc = d["rain"] if method == "oracle" else d["rain"] * (rng.random() < 0.8)
            bb["weather"] = dict(etc_fc=M.kc(i)*d["et0"]*err, rain_fc=rain_fc, sky_fc=d["sky"])
            yield env.timeout(24)

    def sensor_agent():
        while True:
            noise = 0.0 if method == "oracle" else rng.normal(0, 0.005)
            bb["sensor"] = dict(dep=s["dep"] + noise * 1000 * C.ZR)
            yield env.timeout(1)

    def energy_agent():
        while True:
            bb["energy"] = dict(soc=batt.soc, critical=batt.soc <= C.SOC_MIN)
            yield env.timeout(1)

    def optimizer_agent():
        yield env.timeout(0.1)              # after weather and sensor have published
        while True:
            day = int(env.now // 24)
            dep = bb["sensor"]["dep"]
            if method in ("threshold", "solar"):
                if dep >= 0.9 * M.RAW: s["refill"] = True
                if dep <= 2.0:         s["refill"] = False
                depth = min(C.MAX_DEPTH_MM, dep) if s["refill"] else 0.0
                start, share = (6 if method == "threshold" else 10), 1.0
            else:
                w, e = bb["weather"], bb["energy"]
                depth, start, share = plan_day(dep, w["etc_fc"], w["rain_fc"], w["sky_fc"],
                                               e["soc"], seed * 1000 + day)
                if e["critical"]: share = 0.0
            bb["optim"] = dict(depth=depth, start=start, share=share)
            yield env.timeout(24)

    def irrigation_and_cloud_agent():
        yield env.timeout(0.2)              # after the optimiser has published
        while True:
            day, hour = int(env.now // 24), int(env.now % 24)
            d = wx[day]
            if hour == 0:
                s["remaining"] = M.pump_hours(bb["optim"]["depth"])
                s["start"], s["share"] = bb["optim"]["start"], bb["optim"]["share"]
                log["share"].append(s["share"])
            solar = M.solar_w(hour + 0.5, d["sky"])
            run = min(1.0, s["remaining"]) if hour >= s["start"] else 0.0
            if run and not batt.can_pump(solar, run):
                run = 0.0                                   # wait for more sun
            s["remaining"] -= run
            log["pump_batt_wh"] += max(0.0, C.PUMP_W * run - solar * run)
            volume = run * C.PUMP_M3H
            s["dep"] -= volume * C.DRIP_EFF * 1000 / C.AREA_M2
            log["water_m3"] += volume
            per_h = C.IMAGES_PER_DAY / 24
            infer = per_h * (s["share"]*C.E_UPLOAD_WH + (1-s["share"])*C.E_LOCAL_WH)
            load = C.NODE_W + C.PUMP_W * run + infer
            batt.step(solar, load)
            log["power"].append(load); log["soc"].append(batt.soc)
            yield env.timeout(1)

    def soil_model():                                        # end of each day
        yield env.timeout(23.5)
        for i, d in enumerate(wx):
            etc = M.kc(i) * d["et0"]
            eta = M.stress(s["dep"]) * etc
            s["dep"] += eta - d["rain"]
            drain = max(0.0, -s["dep"])
            s["dep"] = max(0.0, s["dep"])
            log["drain"] += drain; log["rain"] += d["rain"]
            log["eta"] += eta; log["etc"] += etc
            log["stress_days"] += int(s["dep"] > M.RAW)
            log["daily"].append((i, d["et0"], s["dep"], log["water_m3"]))
            yield env.timeout(24)

    for agent in (weather_agent, sensor_agent, energy_agent, optimizer_agent,
                  irrigation_and_cloud_agent, soil_model):
        env.process(agent())
    env.run(until=24 * C.DAYS)
    log["unmet_wh"] = batt.unmet
    log["dep_end"] = s["dep"]
    return log
