"""FastAPI backend for the IEEE 39-bus transient-stability demo UI.

Run (from the project root):   .venv\\Scripts\\python ml_tsi\\ui\\app.py --open
or just double-click start_ui.bat.  Serves the single-page app from ml_tsi/ui/static/.

Endpoints
    GET  /api/health     liveness + model-loaded flag
    GET  /api/options    valid input values (locations grouped by ContingencyType, from the dataset)
    GET  /api/topology   buses, branches, generators + diagram x/y (from static/ieee39_layout.js)
    POST /api/predict    per-generator probability/flag/threshold, system result, affected elements,
                         and the simulation ground truth for the same scenario (from the CSV)
    GET  /api/metrics    hold-out test metrics parsed from report.md (+ results/test_metrics.json)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

UI_DIR = Path(__file__).resolve().parent
STATIC_DIR = UI_DIR / "static"
ML_ROOT = UI_DIR.parent                       # ml_tsi/
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

import predict as P                          # noqa: E402  (reuses its model loader + input validation)
from tsi_ml import topology as T             # noqa: E402
from tsi_ml.features import InputValidationError  # noqa: E402
from tsi_ml.selection import combine  # noqa: E402  (model's own OR-of-generators system score)

DATA_PATH = ML_ROOT.parent / "IEEE (1).csv"
REPORT_PATH = ML_ROOT / "report.md"
TEST_METRICS_PATH = ML_ROOT / "results" / "test_metrics.json"
PLOTS_DIR = ML_ROOT / "plots"
LAYOUT_PATH = STATIC_DIR / "ieee39_layout.js"

GENS = list(range(30, 40))
UNSEEN_LOAD_F1 = 0.933   # report.md section 8: leave-one-LoadLevel-out macro F1 (accuracy between simulated levels)
MARGIN = 0.15            # |p - threshold| <= MARGIN  ->  "marginal" (amber) on the UI
# IEEE-39 transformer branches (drawn with a transformer symbol); every other branch is a line.
TRANSFORMERS = {(2, 30), (6, 31), (10, 32), (19, 33), (20, 34), (22, 35), (23, 36), (25, 37),
                (29, 38), (11, 12), (12, 13), (19, 20)}
CTYPE_INFO = {
    "LOAD_BUS_TRIP": ("Load bus trip", "Sudden disconnection of the load at one bus"),
    "DOUBLE_LOAD_BUS_TRIP": ("Double load bus trip", "Simultaneous disconnection of the loads at two buses"),
    "LINE_TRIP": ("Line trip", "3-phase fault on a branch, cleared after 0.3 s by tripping it"),
    "GEN_TRIP": ("Generator trip", "Sudden loss of one generating unit"),
    "DOUBLE_GEN_TRIP": ("Double generator trip", "Simultaneous loss of two generating units"),
}
PLOTS = [
    ("shap_top20.png", "SHAP – top 20 features"),
    ("shap_heatmap.png", "SHAP importance per generator"),
    ("confusion_test.png", "Confusion matrices (hold-out test)"),
    ("roc_curves_test.png", "ROC curves (hold-out test)"),
    ("pr_curves_test.png", "Precision–recall curves (hold-out test)"),
    ("leaderboard.png", "Model leaderboard (5-fold CV)"),
    ("robustness_f1.png", "Generalisation checks"),
    ("eda_rate_by_contingency_type.png", "Unstable rate by contingency type"),
]
FAMILY_NAMES = {"lgbm": "LightGBM", "xgb": "XGBoost", "catboost": "CatBoost",
                "tsireg_lgbm": "LightGBM TSI-regressor", "chain_lgbm": "LightGBM classifier chain",
                "rf": "Random forest", "et": "Extra trees", "logreg": "Logistic regression",
                "svm": "RBF-SVM", "knn": "KNN", "mlp": "Multi-task MLP", "hgb": "HistGradientBoosting"}
KIND_NAMES = {"single": "Single model", "vote": "Soft voting", "stack": "Logistic stacking",
              "or_gens": "OR of generator flags"}


# ------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------
def _nums(loc: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", loc)]


def location_sort_key(loc: str):
    return (loc.split("_")[0], _nums(loc))


def location_label(loc: str) -> str:
    kind, n = loc.split("_")[0], _nums(loc)
    if kind == "BUS":
        return f"Load at bus {n[0]}" if len(n) == 1 else f"Loads at buses {n[0]} & {n[1]}"
    if kind == "LINE":
        a, b = n[0], n[1]
        return f"{'Transformer' if (a, b) in TRANSFORMERS else 'Line'} {a}–{b}"
    return f"Generator G{n[0]}" if len(n) == 1 else f"Generators G{n[0]} & G{n[1]}"


def total_load_mw(load: float) -> float:
    return round(T.BASE_TOTAL_LOAD_MW * load / 100.0, 1)


def affected_elements(loc: str) -> dict:
    """Elements touched by a contingency, for highlighting on the diagram."""
    p = T.parse_location(loc)
    lines = [list(b) for b in sorted(p["removed_branches"])]
    out = {"kind": p["kind"], "buses": sorted(p["removed_buses"]), "loads": sorted(p["removed_buses"]),
           "lines": lines, "line_ids": [f"LINE_{a}_{b}_1" for a, b in lines],
           "generators": [f"G{g}" for g in sorted(p["tripped_gens"])],
           "islanded_buses": [], "islanded_generators": []}
    if p["kind"] == "LINE":            # tripping a branch can separate part of the grid from G39
        adj = T._adjacency(removed_branches=p["removed_branches"])
        ref_island = set(T._bfs(adj, [T.REF_GEN]))
        isl = sorted(b for b in adj if b not in ref_island)
        out["islanded_buses"] = isl
        out["islanded_generators"] = [f"G{g}" for g in T.MODEL_GENS if g in isl]
    return out


def level_of(p: float, thr: float) -> str:
    if abs(p - thr) <= MARGIN:
        return "marginal"
    return "unstable" if p >= thr else "stable"


def read_layout() -> dict:
    txt = LAYOUT_PATH.read_text(encoding="utf-8")
    m = re.search(r"/\*LAYOUT-JSON-START\*/(.*?)/\*LAYOUT-JSON-END\*/", txt, re.S)
    if not m:
        raise RuntimeError(f"Layout JSON markers not found in {LAYOUT_PATH}")
    return json.loads(m.group(1))


def _md_section(md: str, number: int) -> str:
    m = re.search(rf"^## {number}\..*?(?=^## \d+\.|\Z)", md, re.S | re.M)
    return m.group(0) if m else ""


def _md_table(section: str) -> list[dict]:
    rows = [ln.strip() for ln in section.splitlines() if ln.strip().startswith("|")]
    if len(rows) < 3:
        return []
    cells = lambda ln: [c.strip().strip("*").strip() for c in ln.strip("|").split("|")]  # noqa: E731
    head = cells(rows[0])
    return [dict(zip(head, cells(r))) for r in rows[2:]]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pretty_member(name: str) -> str:
    fam = next((f for f in sorted(FAMILY_NAMES, key=len, reverse=True) if name.startswith(f + "-")), None)
    base = FAMILY_NAMES.get(fam, name)
    tags = [t for t in ("smote", "tuned") if f"-{t}" in name]
    return base + (f" ({', '.join(t if t != 'smote' else 'SMOTE' for t in tags)})" if tags else "")


def build_metrics(model) -> dict:
    md = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    table = _md_table(_md_section(md, 7))
    js = json.loads(TEST_METRICS_PATH.read_text()) if TEST_METRICS_PATH.exists() else {}
    per, macro, any_row = [], {}, {}
    keys = {"F1": "f1", "recall": "recall", "precision": "precision", "ROC-AUC": "roc_auc",
            "PR-AUC": "pr_auc", "MCC": "mcc", "bal.acc": "bal_acc", "thr": "threshold"}
    for r in table:
        rec = {v: _num(r.get(k)) for k, v in keys.items()}
        t = r.get("target", "")
        if t.startswith("macro"):
            macro = rec
        elif t == "ANY":
            any_row = rec
        elif t.startswith("G"):
            per.append({"gen": t, **rec})
    if not per and js:                               # fallback: results/test_metrics.json
        for g in T.MODEL_GENS:
            d = js.get(f"Unstable_G{g}", {})
            per.append({"gen": f"G{g}", **{k: d.get(k) for k in keys.values()}})
        macro, any_row = js.get("macro_gen", {}), js.get("Unstable_ANY", {})
    specs = getattr(model, "specs", {}) if model is not None else {}
    for row in per:
        s = specs.get(f"Unstable_{row['gen']}", {})
        row["kind"] = KIND_NAMES.get(s.get("kind"), s.get("kind", "?"))
        row["members"] = [pretty_member(m) for m in s.get("members", [])]
        if row.get("threshold") is None and model is not None:
            row["threshold"] = model.thresholds.get(f"Unstable_{row['gen']}")
    per.append({"gen": "G39", "kind": "Constant 0 (reference machine)", "members": [],
                "f1": None, "recall": None, "precision": None, "roc_auc": None, "threshold": None})
    n_test = re.search(r"n=(\d+)", md)
    families = sorted({pretty_member(m).split(" (")[0] for s in specs.values() for m in s.get("members", [])})
    return {
        "macro": macro, "any": any_row, "per_generator": per,
        "test_size": int(n_test.group(1)) if n_test else None,
        "base_learners": families,
        "fusion": "Decision-level fusion: per generator the best of a single model, a soft vote of the "
                  "top-3 families or a logistic stack of the top-5 is kept (chosen on 5-fold CV); each "
                  "generator has its own decision threshold tuned on out-of-fold predictions.",
        "plots": [{"file": f, "title": t, "url": f"/plots/{f}"} for f, t in PLOTS if (PLOTS_DIR / f).exists()],
        "source": "report.md section 7" if table else "results/test_metrics.json",
    }


# ------------------------------------------------------------------------------------------------
# App state (model + dataset loaded once at startup)
# ------------------------------------------------------------------------------------------------
class AppState:
    model = None
    truth: dict = {}
    options: dict = {}
    metrics: dict = {}
    topology: dict = {}
    lock = threading.Lock()
    load_seconds = 0.0


S = AppState()


def load_everything():
    t0 = time.time()
    S.model = P.load_model()
    cols = ["ScenarioID", "LoadLevel", "DispatchCategory", "ContingencyType", "ContingencyLocation"] + \
           [f"TSI_G{g}" for g in GENS]
    df = pd.read_csv(DATA_PATH, usecols=cols)
    S.truth = {(float(r.LoadLevel), r.DispatchCategory, r.ContingencyLocation): r
               for r in df.itertuples(index=False)}
    by_type = {}
    for ct, locs in df.groupby("ContingencyType")["ContingencyLocation"]:
        by_type[ct] = [{"value": l, "label": location_label(l)}
                       for l in sorted(locs.unique(), key=location_sort_key)]
    S.options = {
        # any value inside [min, max] is accepted (the model interpolates between the simulated levels);
        # "values" are the simulated grid levels that have ground truth in the dataset.
        "LoadLevel": {"min": T.LOAD_RANGE[0], "max": T.LOAD_RANGE[1], "step": 0.5, "input_step": 0.1,
                      "values": sorted(float(x) for x in df["LoadLevel"].unique()),
                      "base_total_load_mw": round(T.BASE_TOTAL_LOAD_MW, 1),
                      "unseen_level_f1": UNSEEN_LOAD_F1},
        "DispatchCategory": sorted(df["DispatchCategory"].unique().tolist()),
        "ContingencyType": [{"value": c, "label": CTYPE_INFO[c][0], "description": CTYPE_INFO[c][1],
                             "count": len(by_type.get(c, []))} for c in T.VALID_CTYPES],
        "ContingencyLocation": by_type,
        "margin": MARGIN,
    }
    S.topology = build_topology()
    S.metrics = build_metrics(S.model)
    run_prediction(100.0, "D1", "LINE_TRIP", "LINE_16_19_1")      # warm-up (first call is slow)
    S.load_seconds = round(time.time() - t0, 1)


def build_topology() -> dict:
    layout = read_layout()
    xy = layout["buses"]
    buses = []
    for b in range(1, T.N_BUS + 1):
        kind = "generator" if b in T.GEN_BUSES else ("load" if b in T.LOAD_MW else "network")
        buses.append({"id": b, "kind": kind, "load_mw": T.LOAD_MW.get(b), "x": xy[str(b)]["x"],
                      "y": xy[str(b)]["y"], "valid_location": f"BUS_{b}" if b in T.LOAD_MW else None})
    branches = [{"id": f"LINE_{a}_{b}_1", "from": a, "to": b, "x_pu": x,
                 "transformer": (a, b) in TRANSFORMERS} for a, b, x in T.BRANCHES]
    gens = [{"id": f"G{g}", "bus": g, "nominal_mw": T.GEN_MW[g], "reference": g == T.REF_GEN,
             "valid_location": f"GEN_{g}" if g in T.MODEL_GENS else None,
             "dir": layout["gens"][str(g)]["dir"]} for g in T.GEN_BUSES]
    return {"buses": buses, "branches": branches, "generators": gens, "load_buses": T.LOAD_BUSES,
            "base_total_load_mw": round(T.BASE_TOTAL_LOAD_MW, 1), "layout": layout}


def run_prediction(load, dispatch, ctype, loc) -> dict:
    X = pd.DataFrame([{"LoadLevel": load, "DispatchCategory": dispatch, "ContingencyType": ctype,
                       "ContingencyLocation": loc}])
    with S.lock:
        X = P.validate_inputs(X)              # same validation as predict.py (raises InputValidationError)
        r = P.predict(X).iloc[0]
    return {"row": r, "clean": X.iloc[0]}


# ------------------------------------------------------------------------------------------------
# FastAPI
# ------------------------------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    if S.model is None:
        print("Loading model + dataset (takes ~20 s) ...", flush=True)
        load_everything()
        print(f"Ready in {S.load_seconds} s.", flush=True)
    yield


app = FastAPI(title="IEEE 39-Bus Transient Stability Predictor", lifespan=lifespan)


@app.middleware("http")
async def no_cache_static(request: Request, call_next):
    resp = await call_next(request)
    if not request.url.path.startswith("/api"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.exception_handler(InputValidationError)
async def _invalid(_, exc: InputValidationError):
    return JSONResponse(status_code=422, content={"detail": str(exc), "error": "invalid_input"})


@app.exception_handler(RequestValidationError)
async def _bad_request(_, exc: RequestValidationError):
    msgs = [f"{'.'.join(str(x) for x in e['loc'][1:])}: {e['msg']}" for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "Invalid request – " + "; ".join(msgs),
                                                  "error": "bad_request"})


class PredictRequest(BaseModel):
    LoadLevel: float
    DispatchCategory: str
    ContingencyType: str
    ContingencyLocation: str


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": S.model is not None, "startup_seconds": S.load_seconds}


@app.get("/api/options")
def options():
    return S.options


@app.get("/api/topology")
def topology():
    return S.topology


@app.get("/api/metrics")
def metrics():
    return S.metrics


@app.post("/api/predict")
def predict_endpoint(req: PredictRequest):
    t0 = time.perf_counter()
    res = run_prediction(req.LoadLevel, req.DispatchCategory, req.ContingencyType, req.ContingencyLocation)
    r, x = res["row"], res["clean"]
    # Generators disconnected by the contingency itself are out of service: units tripped by GEN_TRIP /
    # DOUBLE_GEN_TRIP, and units islanded from the rest of the grid when a line trip cuts their only
    # connection (e.g. LINE_16_19_1 isolates G33 + G34).  Their "loss of synchronism" is just the
    # disconnection, so they are excluded from the stability verdict.
    affected = affected_elements(x["ContingencyLocation"])
    trip_reason = {g: "unit tripped" for g in T.parse_location(x["ContingencyLocation"])["tripped_gens"]}
    for gname in affected["islanded_generators"]:
        trip_reason.setdefault(int(gname[1:]), "islanded by the line trip")
    tripped = set(trip_reason)
    gens = []
    for g in GENS:
        ref = g == T.REF_GEN
        thr = None if ref else float(S.model.thresholds[f"Unstable_G{g}"])
        p = float(r[f"P_Unstable_G{g}"])
        flag = int(r[f"Unstable_G{g}"])          # raw model flag
        out = g in tripped
        gens.append({"gen": f"G{g}", "bus": g, "probability": round(p, 4), "flag": flag,
                     "threshold": None if ref else round(thr, 4), "reference": ref, "tripped": out,
                     "trip_reason": trip_reason.get(g),
                     "in_service": not out, "effective_flag": 0 if out else flag,
                     "status": "TRIPPED" if out else ("UNSTABLE" if flag else "STABLE"),
                     "level": "tripped" if out else ("stable" if ref else level_of(p, thr))})
    p_any = float(r["P_any_unstable"])
    any_flag = int(r["any_unstable"])
    thr_any = float(S.model.thresholds["Unstable_ANY"])
    system = {"probability": round(p_any, 4), "flag": any_flag, "threshold": thr_any,
              "status": "UNSTABLE" if any_flag else "STABLE", "level": level_of(p_any, thr_any),
              "n_unstable": int(r["n_unstable_generators"]), "n_modelled": len(T.MODEL_GENS),
              "excluded": [], "excluded_reason": {}, "basis": "all generators"}
    if tripped:
        live = [gi for gi in gens if not gi["reference"] and gi["in_service"]]
        score = float(combine({"kind": "or_gens"}, [],
                              np.array([[gi["probability"] for gi in live]]),
                              [gi["threshold"] for gi in live])[0])
        n_uns = sum(gi["flag"] for gi in live)
        system.update({"probability": round(score, 4), "flag": int(n_uns > 0), "threshold": 0.5,
                       "status": "UNSTABLE" if n_uns else "STABLE", "level": level_of(score, 0.5),
                       "n_unstable": n_uns, "n_modelled": len(live),
                       "excluded": [f"G{g}" for g in sorted(tripped)], "basis": "in-service generators",
                       "excluded_reason": {f"G{g}": trip_reason[g] for g in sorted(tripped)},
                       "raw": {"probability": round(p_any, 4), "flag": any_flag,
                               "n_unstable": int(r["n_unstable_generators"])}})

    load = round(float(x["LoadLevel"]), 4)
    key =(load, x["DispatchCategory"], x["ContingencyLocation"])
    row = S.truth.get(key)
    truth = {"available": False}
    if row is None:      # off-grid load level: report the nearest simulated levels below / above for reference
        grid = S.options["LoadLevel"]["values"]
        below = max((v for v in grid if v < load), default=None)
        above = min((v for v in grid if v > load), default=None)
        neigh = []
        for lv in (below, above):
            nr = S.truth.get((lv, x["DispatchCategory"], x["ContingencyLocation"])) if lv is not None else None
            if nr is None:
                continue
            gl = [{"gen": f"G{g}", "unstable": int(getattr(nr, f"TSI_G{g}") < 0), "tripped": g in tripped,
                   "tsi": round(float(getattr(nr, f"TSI_G{g}")), 2)} for g in GENS]
            live = [t for t in gl if not t["tripped"]]
            neigh.append({"LoadLevel": lv, "scenario_id": int(nr.ScenarioID), "generators": gl,
                          "any_unstable": int(max(t["unstable"] for t in live)),
                          "n_unstable": sum(t["unstable"] for t in live)})
        truth = {"available": False, "reason": "not_simulated", "neighbours": neigh,
                 "note": f"No simulation exists at {load:g} % load - showing the nearest simulated load levels"}
    if row is not None:
        tg, n_match = [], 0
        for gi in gens:
            g = gi["bus"]
            tsi = float(getattr(row, f"TSI_G{g}"))
            u = int(tsi < 0)
            if gi["tripped"]:                    # out of service in the simulation too -> not compared
                tg.append({"gen": gi["gen"], "unstable": u, "tsi": round(tsi, 2), "match": None, "tripped": True})
                continue
            match = u == gi["flag"]
            n_match += int(match and g != T.REF_GEN)
            tg.append({"gen": gi["gen"], "unstable": u, "tsi": round(tsi, 2), "match": match, "tripped": False})
        any_true = int(max(t["unstable"] for t in tg if not t["tripped"]))
        truth = {"available": True, "scenario_id": int(row.ScenarioID), "generators": tg,
                 "any_unstable": any_true, "system_match": any_true == system["flag"],
                 "n_match": n_match, "n_total": system["n_modelled"],
                 "note": "Simulation ground truth (from dataset): unstable when TSI < 0"
                         + ("; tripped units are out of service and not compared" if tripped else "")}

    ctype = x["ContingencyType"]
    result = {
        "scenario": {"LoadLevel": load, "simulated_level": row is not None,
                     "DispatchCategory": x["DispatchCategory"],
                     "ContingencyType": ctype, "ContingencyLocation": x["ContingencyLocation"],
                     "TotalLoadMW": total_load_mw(load),
                     "type_label": CTYPE_INFO[ctype][0], "location_label": location_label(x["ContingencyLocation"]),
                     "description": CTYPE_INFO[ctype][1]},
        "generators": gens, "system": system, "margin": MARGIN,
        "affected": affected,
        "ground_truth": truth,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    queue_for_psse(result)
    return result


def queue_for_psse(result: dict) -> None:
    """Optional: drop each prediction into a folder for psse_trajectories/watch_ui.py, which simulates the same
    scenario in PSS/E and plots rotor angle + speed deviation. Only active when the TSI_PSSE_QUEUE environment
    variable is set (psse_trajectories/start_ui_with_psse.bat sets it); otherwise does nothing."""
    qdir = os.environ.get("TSI_PSSE_QUEUE")
    if not qdir:
        return
    try:
        q = Path(qdir)
        q.mkdir(parents=True, exist_ok=True)
        s = result["scenario"]
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{int(time.time() * 1000) % 1000:03d}_" \
               f"L{s['LoadLevel']:g}_{s['DispatchCategory']}_{s['ContingencyLocation']}.json"
        tmp = q / (name + ".tmp")
        tmp.write_text(json.dumps(result), encoding="utf-8")
        tmp.replace(q / name)                 # atomic rename: the watcher never sees a half-written file
    except OSError as e:
        print(f"[psse queue] could not write: {e}")


if PLOTS_DIR.exists():
    app.mount("/plots", StaticFiles(directory=PLOTS_DIR), name="plots")
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


# ------------------------------------------------------------------------------------------------
# Launcher
# ------------------------------------------------------------------------------------------------
def _server_alive(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/api/health", timeout=2) as r:
            return json.loads(r.read()).get("status") == "ok"
    except Exception:
        return False


def _open_when_ready(url: str):
    for _ in range(600):
        if _server_alive(url):
            webbrowser.open(url)
            return
        time.sleep(0.25)


def lan_addresses() -> list[str]:
    """IPv4 addresses other devices on the same network can use to reach this PC."""
    ips = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))        # no packet is sent; just picks the outgoing interface
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        ips.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith(("127.", "169.254.")))


def main(argv=None):
    import uvicorn
    ap = argparse.ArgumentParser(description="IEEE 39-bus stability UI server")
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 = this PC only (default); 0.0.0.0 = also reachable from the local network")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true", help="open the browser once the model is loaded")
    a = ap.parse_args(argv)
    shared = a.host in ("0.0.0.0", "")
    local = "127.0.0.1" if shared else a.host
    url = f"http://{local}:{a.port}"
    with socket.socket() as s:
        busy = s.connect_ex((local, a.port)) == 0
    if busy:
        if _server_alive(url):
            print(f"The UI is already running at {url} - opening it.")
            if a.open:
                webbrowser.open(url)
            return 0
        print(f"ERROR: port {a.port} is used by another program. Close it or run with --port 8001.")
        return 1
    if a.open:
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()
    print(f"\n  IEEE 39-Bus Transient Stability Predictor  ->  {url}", flush=True)
    if shared:
        ips = lan_addresses()
        print("\n  Other computers / phones on the SAME Wi-Fi or LAN can open:", flush=True)
        for ip in ips or ["<this PC's IP address - run ipconfig>"]:
            print(f"      http://{ip}:{a.port}", flush=True)
        print("  (If Windows Firewall asks, click 'Allow' for Private networks.)", flush=True)
    print("  (press Ctrl+C or close this window to stop)\n", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
