"""pytest checks for the demo UI backend (ml_tsi/ui/app.py).  Run from ml_tsi/:  python -m pytest tests -q"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ui"))

from fastapi.testclient import TestClient  # noqa: E402

import app as ui_app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(ui_app.app) as c:       # lifespan loads the model + dataset once
        yield c


def _post(client, load, disp, ctype, loc):
    return client.post("/api/predict", json={"LoadLevel": load, "DispatchCategory": disp,
                                             "ContingencyType": ctype, "ContingencyLocation": loc})


# ---------------------------------------------------------------- /api/options
def test_options_grouped_by_type(client):
    o = client.get("/api/options").json()
    assert o["DispatchCategory"] == ["D1", "D2", "D3", "D4", "D5"]
    assert o["LoadLevel"]["values"] == [80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0]
    counts = {t: len(v) for t, v in o["ContingencyLocation"].items()}
    assert counts == {"LOAD_BUS_TRIP": 12, "DOUBLE_LOAD_BUS_TRIP": 66, "LINE_TRIP": 46,
                      "GEN_TRIP": 9, "DOUBLE_GEN_TRIP": 36}
    # each type lists only its own locations
    assert all(x["value"].startswith("LINE_") for x in o["ContingencyLocation"]["LINE_TRIP"])
    assert all(x["value"].count("_") == 2 for x in o["ContingencyLocation"]["DOUBLE_GEN_TRIP"])


# ---------------------------------------------------------------- /api/topology
def test_topology(client):
    t = client.get("/api/topology").json()
    assert len(t["buses"]) == 39 and len(t["branches"]) == 46 and len(t["generators"]) == 10
    assert all(isinstance(b["x"], (int, float)) and isinstance(b["y"], (int, float)) for b in t["buses"])
    assert len({(b["x"], b["y"]) for b in t["buses"]}) == 39          # no two buses on the same spot
    assert sum(b["transformer"] for b in t["branches"]) == 12
    g39 = next(g for g in t["generators"] if g["id"] == "G39")
    assert g39["reference"] and g39["valid_location"] is None
    assert t["base_total_load_mw"] == pytest.approx(3850.4)


# ---------------------------------------------------------------- /api/predict
def test_predict_heavy_case_matches_simulation(client):
    r = _post(client, 110, "D3", "LINE_TRIP", "LINE_3_4_1")
    assert r.status_code == 200
    j = r.json()
    assert len(j["generators"]) == 10
    g39 = j["generators"][-1]
    assert g39["gen"] == "G39" and g39["reference"] and g39["flag"] == 0 and g39["probability"] == 0
    for g in j["generators"][:-1]:
        assert 0 <= g["probability"] <= 1 and 0 < g["threshold"] < 1
        assert g["flag"] == int(g["probability"] >= g["threshold"])
        assert g["level"] in {"stable", "marginal", "unstable"}
    assert j["system"]["status"] == "UNSTABLE" and j["system"]["n_unstable"] == 9
    assert j["affected"]["line_ids"] == ["LINE_3_4_1"]
    gt = j["ground_truth"]
    assert gt["available"] and gt["n_total"] == 9 and gt["n_match"] == 9
    assert j["scenario"]["TotalLoadMW"] == pytest.approx(4235.4, abs=0.1)


def test_predict_stable_case(client):
    j = _post(client, 90, "D5", "LINE_TRIP", "LINE_17_27_1").json()
    assert j["system"]["flag"] == 0 and j["system"]["n_unstable"] == 0
    assert j["ground_truth"]["any_unstable"] == 0


def test_predict_off_grid_load_level(client):
    """Any load inside 80-120 % is accepted; ground truth falls back to the nearest simulated levels."""
    j = _post(client, 97.3, "D5", "LINE_TRIP", "LINE_17_27_1").json()
    assert j["scenario"]["LoadLevel"] == pytest.approx(97.3) and j["scenario"]["simulated_level"] is False
    assert j["scenario"]["TotalLoadMW"] == pytest.approx(3850.4 * 0.973, abs=0.1)
    gt = j["ground_truth"]
    assert gt["available"] is False and [n["LoadLevel"] for n in gt["neighbours"]] == [95.0, 100.0]
    assert all(len(n["generators"]) == 10 for n in gt["neighbours"])
    assert 0 <= j["system"]["probability"] <= 1
    # grid levels still report exact ground truth
    assert _post(client, 95, "D5", "LINE_TRIP", "LINE_17_27_1").json()["scenario"]["simulated_level"] is True


def test_predict_tripped_generators_excluded(client):
    """Units tripped by the contingency are out of service: excluded from the system verdict and the comparison."""
    j = _post(client, 105, "D4", "DOUBLE_GEN_TRIP", "GEN_30_35").json()
    g = {x["gen"]: x for x in j["generators"]}
    assert g["G30"]["status"] == g["G35"]["status"] == "TRIPPED"
    assert g["G30"]["effective_flag"] == 0 and not g["G30"]["in_service"]
    s = j["system"]
    assert s["excluded"] == ["G30", "G35"] and s["n_modelled"] == 7
    live = [x for x in j["generators"] if x["in_service"] and not x["reference"]]
    assert s["n_unstable"] == sum(x["flag"] for x in live) and s["flag"] == int(s["n_unstable"] > 0)
    assert (s["probability"] >= 0.5) == bool(s["flag"])                  # OR-of-generators score
    gt = j["ground_truth"]
    assert gt["n_total"] == 7 and all(t["match"] is None for t in gt["generators"] if t["tripped"])
    # this scenario is stable for every in-service machine in the simulation
    assert gt["any_unstable"] == 0 and s["status"] == "STABLE"
    # non-trip contingencies are unchanged
    s2 = _post(client, 110, "D3", "LINE_TRIP", "LINE_3_4_1").json()["system"]
    assert s2["excluded"] == [] and s2["n_modelled"] == 9


@pytest.mark.parametrize("loc, cut", [("LINE_16_19_1", ["G33", "G34"]), ("LINE_2_30_1", ["G30"])])
def test_predict_islanded_generators_treated_as_tripped(client, loc, cut):
    """A line trip that isolates generators from the grid takes them out of service (excluded like a trip)."""
    j = _post(client, 100, "D4", "LINE_TRIP", loc).json()
    g = {x["gen"]: x for x in j["generators"]}
    for name in cut:
        assert g[name]["tripped"] and g[name]["trip_reason"] == "islanded by the line trip"
    s = j["system"]
    assert s["excluded"] == cut and s["n_modelled"] == 9 - len(cut)
    assert s["n_unstable"] == sum(x["flag"] for x in j["generators"] if x["in_service"] and not x["reference"])
    gt = j["ground_truth"]
    assert gt["n_total"] == 9 - len(cut) and all(t["match"] is None for t in gt["generators"] if t["tripped"])


def test_predict_affected_elements(client):
    a = _post(client, 100, "D1", "LINE_TRIP", "LINE_2_30_1").json()["affected"]
    assert a["islanded_buses"] == [30] and a["islanded_generators"] == ["G30"]
    a = _post(client, 100, "D1", "DOUBLE_GEN_TRIP", "GEN_33_35").json()["affected"]
    assert a["generators"] == ["G33", "G35"] and a["lines"] == []
    a = _post(client, 100, "D1", "DOUBLE_LOAD_BUS_TRIP", "BUS_4_16").json()["affected"]
    assert a["loads"] == [4, 16]


@pytest.mark.parametrize("payload, fragment", [
    ({"LoadLevel": 150, "DispatchCategory": "D1", "ContingencyType": "LINE_TRIP", "ContingencyLocation": "LINE_2_3_1"}, "LoadLevel"),
    ({"LoadLevel": 100, "DispatchCategory": "D9", "ContingencyType": "LINE_TRIP", "ContingencyLocation": "LINE_2_3_1"}, "DispatchCategory"),
    ({"LoadLevel": 100, "DispatchCategory": "D1", "ContingencyType": "GEN_TRIP", "ContingencyLocation": "LINE_2_3_1"}, "inconsistent"),
    ({"LoadLevel": 100, "DispatchCategory": "D1", "ContingencyType": "LINE_TRIP", "ContingencyLocation": "LINE_1_5_1"}, "ContingencyLocation"),
    ({"LoadLevel": "abc", "DispatchCategory": "D1"}, "Invalid request"),
])
def test_predict_invalid_inputs_give_friendly_422(client, payload, fragment):
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 422
    assert fragment in r.json()["detail"]


# ---------------------------------------------------------------- /api/metrics + static
def test_metrics_and_static(client):
    m = client.get("/api/metrics").json()
    assert m["macro"]["f1"] == pytest.approx(0.956) and m["macro"]["recall"] == pytest.approx(0.950)
    assert m["macro"]["roc_auc"] == pytest.approx(0.998) and m["any"]["f1"] == pytest.approx(0.987)
    assert [r["gen"] for r in m["per_generator"]] == [f"G{g}" for g in range(30, 40)]
    assert {"LightGBM", "XGBoost", "CatBoost"} <= set(m["base_learners"])
    assert client.get("/").status_code == 200
    html = client.get("/").text
    assert "cdn" not in html.lower() and "fonts.googleapis" not in html      # fully offline
    assert client.get(m["plots"][0]["url"]).status_code == 200
