# IEEE 39-Bus Transient Stability Prediction

Machine-learning prediction of generator transient stability on the IEEE 39-bus system,
trained on PSS/E dynamic simulations. EE4750 Data Analytics in Power Systems, University of Moratuwa.

Given a load level, a generator dispatch and a contingency, the model predicts which generators
become unstable. A local web UI runs the model, and any scenario can be re-simulated in PSS/E for comparison.

![Example scenario: PSS/E result and ML prediction](TSI_Project/psse_trajectories/output/L110_D3_LINE_3_4_1/summary.png)

## Dataset

7,605 PSS/E simulations: 9 load levels (80-120 %) x 5 dispatches x 169 contingencies.

| Contingency | Count |
|---|---|
| Single load-bus trip | 12 |
| Double load-bus trip | 66 |
| Line trip (3-phase fault at 1.0 s, line tripped at 1.3 s) | 46 |
| Single generator trip | 9 |
| Double generator trip | 36 |

A generator is labelled unstable when its Transient Stability Index is negative:
`TSI = (360 - max|d|) / (360 + max|d|) x 100`, where `d` is its rotor angle relative to G39 over 1-5 s.

## Results

| Evaluation | Macro F1 (G30-G38) | Macro recall |
|---|---|---|
| Hold-out test (1,521 scenarios) | 0.956 | 0.950 |
| Unseen load level | 0.933 | 0.908 |
| Unseen contingency location | 0.860 | 0.867 |

For "any generator unstable", the hold-out F1 is 0.987. Full details are in the
[report](TSI_Project/ml_tsi/report.md).

## Contents

| Path | Purpose |
|---|---|
| `220531B_220465B.py` | Generates the dataset in PSS/E |
| `IEEE39Bus.sav`, `IEEE39BusPowerSystem.dyr` | PSS/E network and dynamic data |
| `TSI_Project/IEEE (1).csv` | Generated dataset |
| `TSI_Project/ml_tsi/` | Training pipeline, trained model, web UI, tests and results |
| `TSI_Project/psse_trajectories/` | Re-simulates UI scenarios in PSS/E and plots them |
| `TSI_Project/codes/` | Standalone PSS/E validation scripts (generator, line and load-bus trips) |

## Run the web UI

Needs Windows and Python 3.12 (64-bit). PSS/E is not required.

1. Run `TSI_Project/setup_ui.bat` once.
2. Run `TSI_Project/start_ui.bat`, then open http://127.0.0.1:8000.

To retrain or run the tests, run `setup_full.bat` instead, then from `TSI_Project/ml_tsi`:

```powershell
..\.venv\Scripts\python.exe -m pytest tests -q
..\.venv\Scripts\python.exe run_pipeline.py --reuse      # reuse the saved tuning runs
```

Without `--reuse`, the pipeline deletes the saved runs in `results/` and starts from scratch.

## Run the PSS/E scripts

These need PSS/E 36.5 and Python 3.14. In `220531B_220465B.py` and the scripts in `TSI_Project/codes/`,
first set `FOLDER` to the folder that contains the `.sav` and `.dyr` files.
See the [trajectory guide](TSI_Project/psse_trajectories/README.md) for re-simulating UI scenarios.
