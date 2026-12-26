# PSS/E rotor-angle and speed-deviation plots for every UI prediction

For each scenario the UI predicts, this folder re-runs the same scenario in **PSS/E** and saves:

| File | Content |
|---|---|
| `summary.png` | rotor angle + speed deviation charts, plus a table: ML prediction (UI) vs PSS/E result per generator |
| `rotor_angle.png` | the `G30_ANG … G39_ANG` channels exactly as PSS/E plots them (absolute angles, 0–5 s) |
| `speed_deviation.png` | the `G30_SPD … G39_SPD` channels exactly as PSS/E plots them |
| `rotor_angle_relative.png` | angle minus G39, which TSI is computed from: green = stable, red = unstable |
| `trajectories.csv` | the time series behind the charts |
| `psse_result.json` | pre-contingency Pg, max angle, TSI and stable/unstable per generator |
| `ui_result.json` | the UI's prediction for the same scenario |
| `<scenario>.outx` | PSS/E channel file. Open it in PSS/E to plot the channels there as well |

They are saved in `output\<scenario>\`, for example `output\L110_D3_LINE_3_4_1\`.

The PSS/E-style charts use one colour per channel, as PSS/E does. The legend gives each machine's PSS/E verdict
(stable / UNSTABLE / TRIPPED / ref), and a tripped unit is dashed. All machines drifting together, for example
after a generator trip, is a change in system frequency, not instability. Stability is judged on the angle
**relative to G39**, which is shown in `rotor_angle_relative.png` (colours as in the UI; angles beyond ±720° are
cut off and the table gives their full maximum).

## Use it

**Automatically, for every prediction:** double-click **`start_ui_with_psse.bat`**.
It opens the UI as usual, plus a watcher window. Every time you press *Run Stability Assessment*,
the scenario is simulated in PSS/E (about 1 s) and the plots are saved to `output\<scenario>\` a few seconds later.
Nothing pops up; the watcher window prints the folder. Keep both windows open.
Option: `start_ui_with_psse.bat --open` also opens `summary.png` each time.

**One scenario by hand:**
```
run_scenario.bat --load 110 --dispatch D3 --loc LINE_3_4_1 --open
run_scenario.bat --json "%USERPROFILE%\Downloads\stability_110pct_D3_LINE_3_4_1.json" --open
```
The second form uses a file saved with the UI's **Export JSON** button.
`..\.venv\Scripts\python.exe watch_ui.py --downloads` does that automatically for every new export,
even when the UI was started with the normal `start_ui.bat`.

## How it works

```
UI (/api/predict) ──JSON──► queue\ ──► watch_ui.py ──► psse_sim.py (PSS/E Python 3.14) ──► .outx + CSV
                                              └────► plot_trajectories.py (.venv)       ──► PNGs
```

* `psse_sim.py` copies the dataset generator (`..\..\220531B_220465B.py`):
  the same case preparation (load scaling, dispatch D1–D5, power flows, conversion, DYR) and the same
  contingency at 1.0 s. For line trips, a 3-phase fault is cleared by tripping the line at 1.3 s.
  Bus and generator trips have no fault. The simulation runs to 5 s, and TSI = (360 − max|δ|)/(360 + max|δ|)·100 over 1–5 s.
  Checked against the dataset for line, generator, double-generator and double-bus trips: TSI agrees to 0.0001.
  It also works for load levels between the simulated 5 % steps (for example 97.5 %).
* The UI only writes to `queue\` when the environment variable `TSI_PSSE_QUEUE` is set, which
  `start_ui_with_psse.bat` does (see `queue_for_psse()` in `ml_tsi\ui\app.py`). With the normal
  `start_ui.bat` the UI behaves exactly as before.
* PSS/E's Python has no matplotlib, so the simulation and the plotting run in two different Pythons.
  Nothing is installed into the global Python.

## Settings (`config.py`)

PSS/E folder and Python (`PSSE_PYTHON = ["py", "-3.14"]` for PSSPY314), the `.sav` / `.dyr` files (default:
the `39Bus` folder that contains `TSI_Project`), the output and queue folders, and the UI address.
This runs on PSS/E Xplore (no licence needed; 50-bus limit, so the 39-bus case fits).

A scenario that was already simulated is not re-run in PSS/E; only its plots are redrawn.
Delete its `output\` folder, or pass `--force` to `run_scenario.bat`, to simulate it again.
