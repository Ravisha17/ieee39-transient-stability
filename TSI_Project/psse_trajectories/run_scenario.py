"""Simulate one scenario in PSS/E and plot rotor angle + speed deviation next to the ML (UI) prediction.

Runs in the project .venv; it starts PSS/E's own Python for the simulation part.

    ..\\.venv\\Scripts\\python.exe run_scenario.py --load 110 --dispatch D3 --loc LINE_3_4_1
    ..\\.venv\\Scripts\\python.exe run_scenario.py --json "%USERPROFILE%\\Downloads\\stability_110pct_D3_LINE_3_4_1.json"

The ML prediction is taken from (first that works): the --json file (the UI's "Export JSON"),
the running UI (POST /api/predict), or the saved model loaded directly.
Results: output\\<scenario>\\summary.png, rotor_angle.png, speed_deviation.png, trajectories.csv, *.outx
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import config as C
from plot_trajectories import make_plots

HERE = Path(C.HERE)
ML_ROOT = Path(C.PROJECT_ROOT) / "ml_tsi"


def scenario_from_ui(ui: dict) -> dict:
    s = ui["scenario"]
    return {"LoadLevel": float(s["LoadLevel"]), "DispatchCategory": s["DispatchCategory"],
            "ContingencyType": s["ContingencyType"], "ContingencyLocation": s["ContingencyLocation"]}


def stem(sc: dict) -> str:
    return f"L{sc['LoadLevel']:g}_{sc['DispatchCategory']}_{sc['ContingencyLocation']}"


def ml_prediction(sc: dict) -> dict | None:
    """The UI's /api/predict result for this scenario; falls back to the saved model if the UI is not running."""
    body = json.dumps(sc).encode()
    try:
        req = urllib.request.Request(C.UI_URL + "/api/predict", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read())
    except Exception:
        pass
    try:                       # same model + same tripped/islanded rules as the UI, without the server
        sys.path.insert(0, str(ML_ROOT))
        import predict as P
        from tsi_ml import topology as T
        res = P.predict_one(sc["LoadLevel"], sc["DispatchCategory"], sc["ContingencyType"],
                            sc["ContingencyLocation"])
        model = P.load_model()
        f = T.location_features(sc["ContingencyLocation"])
        p = T.parse_location(sc["ContingencyLocation"])
        gens, live = [], []
        for g in range(30, 40):
            off = g in p["tripped_gens"] or (g < 39 and f.get(f"island_G{g}") == 1)
            thr = None if g == 39 else float(model.thresholds[f"Unstable_G{g}"])
            flag = int(res[f"Unstable_G{g}"])
            gi = {"gen": f"G{g}", "probability": float(res[f"P_Unstable_G{g}"]), "flag": flag, "threshold": thr,
                  "tripped": off, "trip_reason": ("unit tripped" if g in p["tripped_gens"] else
                                                  "islanded by the line trip") if off else None}
            gens.append(gi)
            if g < 39 and not off:
                live.append(flag)
        n = sum(live)
        return {"scenario": dict(sc), "generators": gens, "source": "saved model (UI not running)",
                "system": {"status": "UNSTABLE" if n else "STABLE", "n_unstable": n, "n_modelled": len(live)}}
    except Exception as e:
        print(f"  (no ML prediction: {e})")
        return None


def run_psse(sc: dict, out_dir: Path):
    cmd = C.PSSE_PYTHON + [str(HERE / "psse_sim.py"), "--load", f"{sc['LoadLevel']:g}",
                           "--dispatch", sc["DispatchCategory"], "--loc", sc["ContingencyLocation"],
                           "--out", str(out_dir)]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, errors="replace")
    if r.returncode != 0 or not (out_dir / "psse_result.json").exists():
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-12:])
        raise RuntimeError(f"PSS/E run failed for {stem(sc)}:\n{tail}")
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""


def process(sc: dict | None = None, ui: dict | None = None, force=False, open_png=False) -> Path:
    if sc is None:
        sc = scenario_from_ui(ui)
    out_dir = Path(C.OUTPUT_DIR) / stem(sc)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{stem(sc)}]")
    csv_path = out_dir / "trajectories.csv"
    old_format = csv_path.exists() and "G30_ANG," not in csv_path.open().readline()   # made before raw angles were saved
    if force or old_format or not (out_dir / "psse_result.json").exists():
        print("  PSS/E: " + run_psse(sc, out_dir))
    else:
        print("  PSS/E: already simulated (use --force to run again)")
    if ui is None:
        ui = ml_prediction(sc)
    if ui is not None:
        (out_dir / "ui_result.json").write_text(json.dumps(ui, indent=1), encoding="utf-8")
    files = make_plots(out_dir)
    m, n = files["agreement"]
    print(f"  plots: {out_dir}" + (f"  | ML vs PSS/E agree on {m}/{n} generators" if n else ""))
    if open_png and hasattr(os, "startfile"):
        os.startfile(files["summary.png"])
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--load", type=float)
    ap.add_argument("--dispatch", help="D1-D5")
    ap.add_argument("--loc", help="ContingencyLocation, e.g. LINE_3_4_1, BUS_16, GEN_30_38")
    ap.add_argument("--ctype", help="ContingencyType (optional, derived from --loc)")
    ap.add_argument("--json", help="a JSON exported from the UI (Export JSON button)")
    ap.add_argument("--force", action="store_true", help="re-run PSS/E even if this scenario was simulated")
    ap.add_argument("--open", action="store_true", help="open summary.png when done")
    a = ap.parse_args(argv)
    if a.json:
        ui = json.loads(Path(a.json).read_text(encoding="utf-8"))
        process(ui=ui, force=a.force, open_png=a.open)
        return
    if a.load is None or not a.dispatch or not a.loc:
        ap.error("give --load, --dispatch and --loc, or --json")
    loc = a.loc.strip().upper()
    kind = loc.split("_")[0]
    n = len(loc.split("_")) - 1
    ctype = a.ctype or {"LINE": "LINE_TRIP", "BUS": "LOAD_BUS_TRIP" if n == 1 else "DOUBLE_LOAD_BUS_TRIP",
                        "GEN": "GEN_TRIP" if n == 1 else "DOUBLE_GEN_TRIP"}.get(kind, "")
    disp = a.dispatch.strip().upper()
    disp = disp if disp.startswith("D") else "D" + disp
    process({"LoadLevel": a.load, "DispatchCategory": disp, "ContingencyType": ctype,
             "ContingencyLocation": loc}, force=a.force, open_png=a.open)


if __name__ == "__main__":
    main()
