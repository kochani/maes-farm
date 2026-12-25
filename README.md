# MAES-Farm: build the results step by step

    python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

| Step | File | What it does |
|---|---|---|
| 1 | config.py | all parameters |
| 2 | climate.py | synthetic weather, ET0 |
| 3 | models.py | crop, soil, panel, battery |
| 4 | optimizer.py | NSGA-II daily plan |
| 5 | simulation.py | six agents in SimPy |
| check | test_sanity.py | `python3 test_sanity.py` |
| 6 | run_experiments.py | `python3 run_experiments.py` -> results_raw.csv (about 3 min) |
| 7 | make_results.py | `python3 make_results.py` -> tables and figures |
| 7b | analyze.py | `python3 analyze.py` -> numbers used in the Discussion |
| A | train_classifier.py | optional: accuracy.json, then repeat steps 6-7 |
| B | ppo_baseline.py | optional: PPO water use |

## Methods
threshold: refill when depletion reaches 0.9 RAW, pump from 06:00, always cloud.
solar: the same rule, pump from 10:00.
maes: NSGA-II with noisy forecast and sensor. oracle: same optimiser, perfect forecast and sensor.

## Differences from the current paper (update the text to match)
Plot 500 m2 (not 1 ha); 400 Wp panel; 300 Wh battery; 120-day season (not 365); decisions once a day
(not every 5 min); FC 0.23 and root depth 0.70 m; "critical" means battery <= 20 %; no sensor duty-cycle
variable; the centralised baseline is a perfect-information one.

## Not covered
Parameters are assumptions, not field measurements. Ten seeds vary weather and noise only.
