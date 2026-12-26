# IEEE 39-Bus Transient Stability Predictor: demo UI

A local, fully offline web app that runs the trained model (`ml_tsi/models/final_model.joblib`) live.
You pick an operating condition and a contingency, and the app predicts which generators lose synchronism.
The prediction is shown on an interactive IEEE 39-bus one-line diagram and in an animated result popup.
For every scenario it also shows the simulated ground truth from the dataset.

## 1. Start it

**Double-click `start_ui.bat`** in the project root (`Data analytics\start_ui.bat`).

* It activates `.venv` and starts the server at **http://127.0.0.1:8000**.
* Your default browser opens by itself once the model is loaded (about 20 s on the first start, about 6 s after that).
* Keep the black console window open while you present. Closing it stops the server.
* If you double-click it while the UI is already running, it just opens the browser again.

Manual start, from the project root:

```powershell
.venv\Scripts\activate
python ml_tsi\ui\app.py --open            # --port 8001 if 8000 is taken
```

**Open it from other computers or phones on the same Wi-Fi.** Double-click `start_ui_network.bat` instead.
The console prints an address such as `http://10.176.5.119:8000`, and anyone on the **same** Wi-Fi or LAN can open it
while your PC keeps the window open. When Windows Firewall asks, click **Allow**. Set the Wi-Fi to *Private*
(Settings → Network & internet → Wi-Fi → your network → Network profile type → Private), otherwise Windows blocks
other devices. The app has no login, so only share it on networks you trust. It is not reachable over the internet.

No internet connection is needed. Every library (`static/vendor/html2canvas.min.js`) is stored locally,
and the page uses the system font (Segoe UI). It loads nothing from a CDN or Google Fonts.

## 2. Use it

| Area | What to do |
|---|---|
| **Left panel** | Load level: any value from 80 to 120 %. Drag the slider (0.5 % steps) or click the big number and type an exact value such as `97.3`, then press Enter to run. The total MW updates live. Values between the simulated 5 % steps are marked *Interpolated*, and the comparison then shows the two nearest simulated load levels instead of an exact ground truth. Values outside 80–120 % are refused, because the model was only trained on that range. Also: dispatch D1–D5, 5 contingency-type cards, searchable location box (type e.g. `16 19`, `bus 4` or `G33`). It only lists locations of the selected type. |
| **Diagram** | Hover any bus, line, transformer or generator for details. **Click** a line to select a line fault, a load bus to select a load trip, or a generator to select a generator trip. For the *double* types, click two elements one after the other. The selected contingency flashes: a red ⚡ and breaker ✕ on a faulted line, a red bus bar on a tripped load, a crossed-out generator for a unit trip. Parts that become islanded from G39 are greyed out, and a callout at the bottom right describes the event. |
| **Diagram colours** | Blue = transmission line, purple = transformer, teal = load bus with its load arrow, indigo = generator bus, blue-violet circle = generator, grey = G39 (reference). |
| **Run Stability Assessment** | Shows a short "analysis" animation, then opens the result popup. Afterwards every generator on the diagram, and the branch connecting it to the grid, turns green, amber or red and shows its probability. Unstable machines pulse. |
| **Result popup** | Overall gauge (P(any generator unstable)) with the SYSTEM STABLE / UNSTABLE banner; 9 generator meters for G30–G38, where the tick is that generator's decision threshold (G39 is the constant reference machine, so it is not shown in the popup); a risk-sorted bar chart; a **comparison with the simulation** (ML vs dataset label, TSI, ✔/✘, "matched 9/9"), which you can hide with the *show* switch. Buttons: Export PNG, Export JSON, Show on diagram (keeps the colours), Close (clears them). |
| **Demo scenarios** | Six one-click presets in the left panel. Each one loads a scenario and runs it. |
| **Model info tab** | Hold-out test KPIs, the prediction pipeline and fusion explanation, per-generator F1, recall, precision and ROC-AUC with the chosen ensemble, and the SHAP and evaluation plots from `ml_tsi/plots/` (click a plot to enlarge it). |

Keyboard shortcuts: **Enter** runs the assessment, **R** picks a random scenario, **P** toggles presentation mode
(full screen, less clutter, bigger diagram and popup), **T** switches between the light and dark theme, and **Esc** closes the popup.

**Generator trips and islanded generators.** For `GEN_TRIP` and `DOUBLE_GEN_TRIP`, the tripped unit is disconnected
by the contingency itself, so its loss of synchronism is not instability. The same applies when a **line trip cuts a
generator off from the grid**. Eleven line trips do this: 2–30 (G30), 6–31 (G31), 10–32 (G32), 16–19 (G33 + G34),
19–20 (G34), 19–33 (G33), 20–34 (G34), 22–35 (G35), 23–36 (G36), 25–37 (G37) and 29–38 (G38). These generators
are also marked **TRIPPED**, with the reason "islanded by the line trip", and crossed out on the diagram. These units are shown as **TRIPPED / OFF**, and the system verdict,
the gauge and the "X of N" count use only the in-service generators. The gauge uses the model's own
OR-of-generators score, which is ≥ 0.5 when at least one in-service generator is flagged. The simulation comparison
excludes the tripped units in the same way. The raw model output for the tripped units is still in the JSON export
(`system.raw`, and each generator's `probability`/`flag`). Across the 2,025 generator-trip scenarios in the dataset, this
changes the system "unstable" rate from 85 % (counting tripped units) to 13 % (in-service units only).

Colour meaning: green = stable, amber = marginal (probability within ±0.15 of that generator's threshold),
red = unstable. Grey = not assessed yet. G39 is the reference machine and is always stable.

## 3. Best "wow" scenarios for the presentation

All of the following were run through `/api/predict`. In every one the model agrees with the simulation on **9/9 generators**.

1. **Tipping point (same fault, +5 % load).** Line 17–27 fault, dispatch **D5**:
   at **90 %** the system is **STABLE** (0/9, P(any) = 0.25); at **95 %** it becomes **UNSTABLE** with **8/9** generators.
   Use the two "Tipping point" presets, or move the slider from 90 to 95 and press Enter.
2. **Dispatch decides stability.** Line 15–16 fault at **100 %** load:
   **D1 → STABLE** (0/9) versus **D3 → UNSTABLE** (all 9 generators). Only the dispatch button changes.
3. **Local vs. system-wide instability.** Line 21–22 fault at 85 %, D5: only **G35 and G36**, the two
   machines behind the fault, go unstable. Compare with the heavy case **110 %, D3, LINE_3_4_1** → 9/9 unstable.

Other scenarios that were checked: 120 % D2 `GEN_32` → only G32 unstable; 100 % D1 `BUS_16` → G33–G36 unstable;
100 % D1 `LINE_2_30_1` → G30 is islanded and unstable (the islanding is shown on the diagram).

## 4. Customise

* **Theme**: light is the default. The ☀/🌙 button in the header (or key **T**) switches to the dark
  "control-room" theme, and the browser remembers the choice.
* **Colours**: edit the tokens at the top of `static/style.css`. The light theme is in `:root` and the dark theme
  in `:root[data-theme="dark"]` (`--stable`, `--marginal`, `--unstable`, `--accent`, `--bg-0` …). The gauges and
  the diagram read the same variables. Don't use CSS `color-mix()` inside the popup, because the PNG export can't render it.
* **Title / subtitle**: edit `<h1 id="app-title">` and `.subtitle` in `static/index.html` (and `<title>`).
* **Marginal band**: `MARGIN = 0.15` in `app.py`.
* **Diagram positions**: `static/ieee39_layout.js`. The page and `/api/topology` both use this file.
  Keep the block between the `LAYOUT-JSON` markers strict JSON. The electrical data (branches, reactances, loads)
  comes from `tsi_ml/topology.py`.
* **Demo presets**: the `<button class="preset" data-s="load|dispatch|type|location">` entries in `index.html`.

## 5. API

| Method | Path | Returns |
|---|---|---|
| GET | `/api/health` | `{"status": "ok", "model_loaded": true}` |
| GET | `/api/options` | load levels, dispatches, contingency types, locations grouped by type (from the CSV) |
| GET | `/api/topology` | 39 buses, 46 branches (12 transformers), 10 generators, x/y layout |
| POST | `/api/predict` | body `{"LoadLevel":110,"DispatchCategory":"D3","ContingencyType":"LINE_TRIP","ContingencyLocation":"LINE_3_4_1"}` → per-generator probability/flag/threshold/level, system result, affected elements, simulation ground truth |
| GET | `/api/metrics` | hold-out metrics parsed from `report.md` section 7, the ensemble per generator, plot list |

Invalid input returns HTTP 422 with a readable `detail` message, produced by the same validation as `predict.py`.

## 6. Files and tests

```
ml_tsi/ui/app.py                 FastAPI backend (loads the model once at startup)
ml_tsi/ui/static/index.html      page structure
ml_tsi/ui/static/style.css       theme + layout
ml_tsi/ui/static/app.js          diagram, inputs, popup, gauges, export
ml_tsi/ui/static/ieee39_layout.js  diagram coordinates
ml_tsi/tests/test_ui_api.py      pytest tests for the API
start_ui.bat                     one-click launcher (project root)
```

Run the tests from `ml_tsi/`: `..\.venv\Scripts\python -m pytest tests -q`

**Troubleshooting.** "Server offline" in the header means the console window was closed, so double-click `start_ui.bat` again.
"Port 8000 is used by another program" means you should close that program or run `python ml_tsi\ui\app.py --open --port 8001`.
