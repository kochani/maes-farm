"""STEP 4 - daily NSGA-II: irrigation depth, pump start hour, cloud share."""
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
import config as C
import models as M

class DayPlan(Problem):
    def __init__(self, depletion, etc_fc, rain_fc, sky_fc, soc):
        super().__init__(n_var=3, n_obj=3, xl=[0, 6, 0], xu=[C.MAX_DEPTH_MM, 15, 1])
        self.s = (depletion, etc_fc, rain_fc, sky_fc, soc)

    def _evaluate(self, X, out, *a, **k):
        dep, etc, rain, sky, soc = self.s
        depth, start, share = X[:, 0], X[:, 1], X[:, 2]
        f1 = np.maximum(0, dep + etc - rain - depth - 0.9 * M.RAW)          # mm
        hours = M.pump_hours(depth)
        sun = np.array([np.mean([M.solar_w(h, sky) for h in np.arange(s, s + max(t, 0.1), 0.25)])
                        for s, t in zip(start, hours)])
        from_batt = np.maximum(0, C.PUMP_W - sun) * hours
        upload = share * C.IMAGES_PER_DAY * C.E_UPLOAD_WH * (1 + 3 * max(0, 0.6 - soc))
        f2 = C.PUMP_W * hours + from_batt + upload                           # weighted Wh
        f3 = (1 - share) * (C.ACC_CLOUD - C.ACC_LOCAL)                       # accuracy loss
        out["F"] = np.column_stack([f1, f2, f3])

def plan_day(depletion, etc_fc, rain_fc, sky_fc, soc, seed):
    res = minimize(DayPlan(depletion, etc_fc, rain_fc, sky_fc, soc), NSGA2(pop_size=C.POP),
                   ("n_gen", C.GEN), seed=seed, verbose=False)
    F, X = np.atleast_2d(res.F), np.atleast_2d(res.X)
    score = C.W_DEFICIT*F[:, 0] + C.W_ENERGY*F[:, 1] + C.W_ACC*F[:, 2]
    x = X[np.argmin(score)]
    depth = float(x[0]) if x[0] >= 0.5 else 0.0          # ignore tiny doses
    return depth, int(round(x[1])), float(x[2])
