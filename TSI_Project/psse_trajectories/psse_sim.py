"""Run ONE dataset scenario in PSS/E and save its rotor-angle / speed-deviation trajectories.

Runs under PSS/E's own Python (not the project .venv), e.g.

    py -3.14 psse_sim.py --load 110 --dispatch D3 --loc LINE_3_4_1 --out output\\L110_D3_LINE_3_4_1

The simulation is set up exactly like the dataset generator
(..\\..\\220531B_220465B.py):
  * case preparation: load scaling, dispatch D1-D5 (applied twice), power flows, conversion, DYR
  * contingency at 1.00 s
      LINE_a_b_c      3-phase fault on the branch, branch tripped at 1.30 s (fault not cleared separately)
      BUS_a / BUS_a_b load bus(es) tripped, no fault
      GEN_a / GEN_a_b machine(s) tripped, no fault
  * simulation to 5.00 s; TSI from the max |angle - angle_G39| in the 1-5 s window:
      TSI = (360 - dmax) / (360 + dmax) * 100      (TSI < 0  ->  unstable)

Writes into --out:
  <stem>.outx          PSS/E channel file (open it in PSS/E to plot there too)
  trajectories.csv     time, G30_ANG..G39_ANG (deg, the PSS/E channels), G30_ANG_REL..G39_ANG_REL
                       (deg, relative to G39, used for TSI), G30_SPD..G39_SPD (pu)
  psse_result.json     scenario, pre-contingency Pg, max angle + TSI + stable flag per generator

Only the standard library + psspy/dyntools are used, so nothing has to be installed into PSS/E's Python.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time

import config as C

for p in reversed(C.PSSE_PATHS):
    if p not in sys.path:
        sys.path.insert(0, p)
# PSS/E loads helper DLLs (PSSTABLES.DLL, FILEINFO.DLL ...) through PATH; without this, opening the
# .sav file fails with "Bad unit number".
os.environ["PATH"] = ";".join([os.path.join(C.PSSE_VERSION_DIR, "PSSBIN"),
                               os.path.join(C.PSSE_VERSION_DIR, "PSSLIB"), os.environ.get("PATH", "")])
if hasattr(os, "add_dll_directory"):
    for p in C.PSSE_PATHS:
        if os.path.isdir(p):
            os.add_dll_directory(p)

# ============================================================
# DATA COPIED FROM THE DATASET GENERATOR (keep identical)
# ============================================================
GEN_BUSES = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
REF_BUS = 39
BASE_LOADS = {3: (322.0, 2.4), 4: (500.0, 184.0), 7: (233.8, 84.0), 8: (522.0, 176.0),
              12: (7.5, 88.0), 15: (320.0, 153.0), 16: (329.0, 32.3), 18: (158.0, 30.0),
              20: (628.0, 103.0), 21: (274.0, 115.0), 23: (247.5, 84.6), 24: (308.6, -92.2)}
BASE_GEN_DISPATCH = {30: 250.0, 31: 677.4318, 32: 650.0, 33: 632.0, 34: 508.0, 35: 650.0001,
                     36: 560.0001, 37: 540.0001, 38: 829.9998, 39: 1000.0}
DISPATCH_VARIATIONS = {
    1: {30: 1.00, 31: 1.00, 32: 1.00, 33: 1.00, 34: 1.00, 35: 1.00, 36: 1.00, 37: 1.00, 38: 1.00},
    2: {30: 1.15, 31: 1.10, 32: 1.10, 33: 0.95, 34: 0.90, 35: 0.90, 36: 0.90, 37: 0.90, 38: 0.90},
    3: {30: 0.90, 31: 0.90, 32: 0.90, 33: 1.15, 34: 1.15, 35: 1.10, 36: 0.90, 37: 0.90, 38: 0.90},
    4: {30: 0.90, 31: 0.90, 32: 0.90, 33: 0.90, 34: 0.90, 35: 0.90, 36: 1.15, 37: 1.15, 38: 1.10},
    5: {30: 1.10, 31: 0.95, 32: 1.05, 33: 0.95, 34: 1.05, 35: 0.95, 36: 1.05, 37: 0.95, 38: 1.05},
}
FAULT_TIME = 1.00        # contingency applied
CLEAR_TIME = 1.30        # faulted line tripped (line trips only)
FINAL_TIME = 5.00
TSI_WINDOW = (1.00, 5.00)


def parse_location(loc: str) -> dict:
    """'LINE_3_4_1' / 'BUS_16' / 'BUS_4_8' / 'GEN_32' / 'GEN_30_38'  ->  contingency description."""
    m = re.fullmatch(r"(LINE|BUS|GEN)_(\d+(?:_\d+)*)", loc.strip().upper())
    if not m:
        raise ValueError(f"Cannot parse ContingencyLocation '{loc}'")
    kind, nums = m.group(1), m.group(2).split("_")
    if kind == "LINE":
        if len(nums) != 3:
            raise ValueError(f"Line location must be LINE_from_to_ckt, got '{loc}'")
        return {"kind": "LINE", "line": (int(nums[0]), int(nums[1]), nums[2])}
    buses = [int(n) for n in nums]
    if len(buses) not in (1, 2):
        raise ValueError(f"Expected one or two buses in '{loc}'")
    if kind == "BUS":
        bad = [b for b in buses if b not in BASE_LOADS]
        if bad:
            raise ValueError(f"Bus {bad} is not one of the 12 load buses {sorted(BASE_LOADS)}")
        return {"kind": "BUS", "buses": buses}
    bad = [b for b in buses if b not in GEN_BUSES or b == REF_BUS]
    if bad:
        raise ValueError(f"G{bad} cannot be tripped (generators 30-38 only; G39 is the reference)")
    return {"kind": "GEN", "gens": buses}


def stem_of(load: float, dispatch: int, loc: str) -> str:
    return f"L{load:g}_D{dispatch}_{loc.upper()}"


# ============================================================
# CASE PREPARATION (same sequence as fresh_case() in the dataset generator)
# ============================================================
def load_scenario(load_level):
    s = load_level / 100.0
    return {b: (p * s, q * s) for b, (p, q) in BASE_LOADS.items()}


def generator_dispatch(load_level, dispatch_number):
    f = DISPATCH_VARIATIONS[dispatch_number]
    non_ref = [b for b in GEN_BUSES if b != REF_BUS]
    target = sum(BASE_GEN_DISPATCH[b] for b in non_ref) * load_level / 100.0
    raw = {b: BASE_GEN_DISPATCH[b] * f[b] for b in non_ref}
    norm = target / sum(raw.values())
    d = {b: raw[b] * norm for b in non_ref}
    d[REF_BUS] = BASE_GEN_DISPATCH[REF_BUS]
    return d


def prepare_case(psspy, load_level, dispatch_number):
    _i, _f = psspy.getdefaultint(), psspy.getdefaultreal()

    def fnsl(stage):
        ierr = psspy.fnsl([0, 0, 0, 1, 1, 0, 99, 0])
        if ierr != 0:
            raise RuntimeError(f"Power flow failed ({stage}), ierr={ierr}")
        if psspy.solved() != 0:
            raise RuntimeError(f"Power flow did not converge ({stage}) - the dataset skips such cases")

    def dispatch(d):
        for bus, p in d.items():
            ierr = psspy.machine_chng_2(bus, "1", [_i] * 6, [p] + [_f] * 16)
            if ierr != 0:
                raise RuntimeError(f"Dispatch change failed at bus {bus}, ierr={ierr}")

    if psspy.case(C.SAV_FILE) != 0:
        raise RuntimeError(f"Could not load SAV file {C.SAV_FILE}")
    fnsl("base case")
    for bus, (p, q) in load_scenario(load_level).items():
        psspy.load_chng_4(bus, " 1", [_i] * 6, [p, q, _f, _f, _f, _f])
    fnsl("after load change")
    gd = generator_dispatch(load_level, dispatch_number)
    dispatch(gd)
    fnsl("after dispatch (1)")
    dispatch(gd)
    fnsl("after dispatch (2)")
    pg = {}
    for b in GEN_BUSES:
        ierr, p = psspy.macdat(b, "1", "P")
        pg[f"Pg{b}"] = round(p, 4) if ierr == 0 else None
    psspy.conl(0, 1, 1, [0, 0], [100, 0, 0, 100])
    psspy.conl(0, 1, 2, [0, 0], [100, 0, 0, 100])
    psspy.conl(0, 1, 3, [0, 0], [100, 0, 0, 100])
    psspy.cong(0)
    psspy.ordr(0)
    psspy.fact()
    psspy.tysl(0)
    if psspy.dyre_new([1, 1, 1, 1], C.DYR_FILE, "", "", "") != 0:
        raise RuntimeError(f"Could not load DYR file {C.DYR_FILE}")
    return pg


def setup_channels(psspy):
    """Same channel order as the dataset: 1-10 angles G30-G39, 11 = G39 reference, 12-21 speed deviation."""
    try:
        psspy.delete_all_plot_channels()
    except Exception:
        pass
    for b in GEN_BUSES:
        psspy.machine_array_channel([-1, 1, b], "1", f"G{b}_ANG")
    psspy.machine_array_channel([-1, 1, REF_BUS], "1", "REF_ANG")
    for b in GEN_BUSES:
        psspy.machine_array_channel([-1, 7, b], "1", f"G{b}_SPD")


def run_contingency(psspy, c, out_file):
    def ok(ierr, what):
        if ierr != 0:
            raise RuntimeError(f"{what} failed, ierr={ierr}")

    ok(psspy.strt_2([0, 0], out_file), "Dynamic simulation start")
    psspy.run(0, FAULT_TIME, 1, 1, 1)
    if c["kind"] == "LINE":
        f, t, ckt = c["line"]
        ok(psspy.dist_branch_fault(f, t, ckt, 1, 345.0, [0.0, -0.2E+10]), f"3PH fault on line {f}-{t}")
        psspy.run(0, CLEAR_TIME, 1, 1, 1)
        ok(psspy.dist_branch_trip(f, t, ckt), f"Trip of line {f}-{t}")        # fault NOT cleared separately
    elif c["kind"] == "BUS":
        for b in c["buses"]:
            ok(psspy.dist_bus_trip(b), f"Trip of bus {b}")
    else:
        for g in c["gens"]:
            ok(psspy.dist_machine_trip(g, "1"), f"Trip of G{g}")
    psspy.run(0, FINAL_TIME, 1, 1, 1)


def simulate(load_level: float, dispatch_number: int, location: str, out_dir: str) -> dict:
    if dispatch_number not in DISPATCH_VARIATIONS:
        raise ValueError("Dispatch must be 1-5 (D1-D5)")
    if not 0 < load_level <= 200:
        raise ValueError("LoadLevel must be a percentage, e.g. 80-120")
    c = parse_location(location)
    os.makedirs(out_dir, exist_ok=True)
    stem = stem_of(load_level, dispatch_number, location)
    out_file = os.path.join(out_dir, stem + ".outx")

    import psspy
    import dyntools
    try:
        psspy.pssehalt_2()
    except Exception:
        pass
    psspy.psseinit(150)
    if C.QUIET_PSSE:     # 6 = "no output": hide PSS/E's progress / report text
        for fn in (psspy.report_output, psspy.progress_output):
            try:
                fn(6, "", [0, 0])
            except Exception:
                pass

    t0 = time.time()
    pg = prepare_case(psspy, load_level, dispatch_number)
    setup_channels(psspy)
    run_contingency(psspy, c, out_file)
    _, _, ch = dyntools.CHNF(out_file).get_data()
    tvec = list(ch["time"])
    ref = ch[11]

    # relative angles (deg) and speed deviation (pu)
    ang = {g: [ch[i + 1][k] - ref[k] for k in range(len(tvec))] for i, g in enumerate(GEN_BUSES)}
    spd = {g: list(ch[i + 12]) for i, g in enumerate(GEN_BUSES)}
    raw = {g: list(ch[i + 1]) for i, g in enumerate(GEN_BUSES)}      # PSS/E channel values, as PSS/E plots them
    with open(os.path.join(out_dir, "trajectories.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time"] + [f"G{g}_ANG" for g in GEN_BUSES] + [f"G{g}_ANG_REL" for g in GEN_BUSES]
                   + [f"G{g}_SPD" for g in GEN_BUSES])
        for k, t in enumerate(tvec):
            w.writerow([round(t, 6)] + [round(raw[g][k], 6) for g in GEN_BUSES]
                       + [round(ang[g][k], 6) for g in GEN_BUSES] + [round(spd[g][k], 9) for g in GEN_BUSES])

    # TSI exactly like compute_tsi() in the dataset generator
    win = [k for k, t in enumerate(tvec) if TSI_WINDOW[0] <= t <= TSI_WINDOW[1]]
    gens = {}
    for g in GEN_BUSES:
        md = max(abs(ang[g][k]) for k in win)
        tsi = (360.0 - md) / (360.0 + md) * 100.0
        gens[f"G{g}"] = {"max_angle": round(md, 4), "tsi": round(tsi, 4), "unstable": int(tsi < 0),
                         "angle_initial": round(ang[g][0], 4)}
    res = {"scenario": {"LoadLevel": load_level, "DispatchCategory": f"D{dispatch_number}",
                        "ContingencyLocation": location.upper(), "contingency": c["kind"]},
           "timing": {"fault_time": FAULT_TIME, "clear_time": CLEAR_TIME if c["kind"] == "LINE" else None,
                      "final_time": FINAL_TIME, "tsi_window": list(TSI_WINDOW)},
           "pre_contingency_pg": pg, "generators": gens, "outx": os.path.basename(out_file),
           "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out_dir, "psse_result.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--load", type=float, required=True, help="LoadLevel in %%, e.g. 110 or 97.5")
    ap.add_argument("--dispatch", required=True, help="D1-D5 (or 1-5)")
    ap.add_argument("--loc", required=True, help="ContingencyLocation, e.g. LINE_3_4_1, BUS_16, GEN_30_38")
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args(argv)
    d = int(str(a.dispatch).upper().lstrip("D"))
    res = simulate(a.load, d, a.loc, a.out)
    unstable = [g for g, v in res["generators"].items() if v["unstable"]]
    print(f"PSS/E done in {res['seconds']} s | unstable (TSI<0): {', '.join(unstable) or 'none'}")


if __name__ == "__main__":
    main()
