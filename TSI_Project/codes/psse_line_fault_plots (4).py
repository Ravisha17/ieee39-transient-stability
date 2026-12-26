# ============================================================
# PSS/E VALIDATION RUN -- LINE FAULT  ->  CHANNEL PLOT FILE
#
# Reproduces ONE dataset scenario in PSS/E so its rotor angle and
# speed deviation plots can be compared with the ML model:
#
#   operating condition = LOAD_LEVEL (80-120 %) + GENERATOR_DISPATCH (D1-D5)
#   contingency         = 3PH fault on a line, line tripped at CLEAR_TIME
#
# ROTOR ANGLES ARE RECORDED RELATIVE TO G39 (bus 39), the same
# reference the dataset uses for its TSI labels. This is done with
# PSS/E's relative-angle option (set_relang), so the G<bus>_ANG_rel39
# channels in the .outx are already (delta_Gi - delta_G39) and plot
# directly in PSS/E. G39's own channel should then sit at 0.
# The script checks afterwards that this worked, and as a backup
# also writes the relative angles to a CSV next to the .outx.
#
# Case preparation (load scaling, dispatch, power flows, conversion)
# is copied from the main dataset generator, so the pre-fault state
# matches the dataset row for the same LoadLevel / GeneratorDispatch.
#
# Output (named after the scenario), e.g.
#   L100_D3_fault_26_27_ckt1.outx             (open in PSS/E)
#   L100_D3_fault_26_27_ckt1_relangles.csv    (backup, relative to G39)
# Open in PSS/E: File > Open > the .outx > right-click a channel >
# New Plot / Add to Plot.
# ============================================================

import sys
import os
import csv

# ------------------------------------------------------------
# PSS/E PATH -- set for the machine you run this on.
# ------------------------------------------------------------
sys.path.insert(0, r"C:\Program Files\PTI\PSSE36\36.5\PSSBIN")
sys.path.insert(0, r"C:\Program Files\PTI\PSSE36\36.5\PSSPY314")

import psspy
import dyntools

try:
    psspy.pssehalt_2()
except:
    pass

psspy.psseinit(150)

# Default-value placeholders used by load_chng_4 / machine_chng_2.
_i = psspy.getdefaultint()
_f = psspy.getdefaultreal()


# ============================================================
# FILES
# ============================================================

FOLDER = r"F:\ACADEMICS\Sem 7\Data Analytics\39Bus"

SAV_FILE = os.path.join(FOLDER, "IEEE39Bus.sav")
DYR_FILE = os.path.join(FOLDER, "IEEE39BusPowerSystem.dyr")

# ".outx" needs a recent PSS/E (35+). On PSS/E 33 use ".out".
OUT_EXT = ".outx"


# ============================================================
# ==============  EDIT THIS SECTION  =========================
# ============================================================

# --- Operating condition (same meaning as in the dataset) ---
LOAD_LEVEL = 104    # any value in %, e.g. 103 (training range 80-120)
GENERATOR_DISPATCH = 2    # 1-5  ->  D1-D5

# --- Faulted line: (from_bus, to_bus, circuit id) ---
FAULT_FROM_BUS = 13
FAULT_TO_BUS = 14
FAULT_CKT = "1"

# --- Timing: keep identical to the dataset generator ---
FAULT_TIME = 1.00         # 3PH fault applied
CLEAR_TIME = 1.30         # faulted line tripped
FINAL_TIME = 5.00         # must be >= 5.00 for the dataset TSI window

# --- Generators to record (keep G39: it is the angle reference) ---
MONITOR_GEN_BUSES = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39]

# ============================================================
# ==============  END EDIT SECTION  ==========================
# ============================================================


# ============================================================
# DATA COPIED FROM THE MAIN DATASET GENERATOR
# ============================================================

GEN_BUSES = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
REF_BUS = 39

LOAD_LEVELS = [80, 85, 90, 95, 100, 105, 110, 115, 120]

BASE_LOADS = {
    3:  (322.0,   2.4),
    4:  (500.0, 184.0),
    7:  (233.8,  84.0),
    8:  (522.0, 176.0),
    12: (7.5,    88.0),
    15: (320.0, 153.0),
    16: (329.0,  32.3),
    18: (158.0,  30.0),
    20: (628.0, 103.0),
    21: (274.0, 115.0),
    23: (247.5,  84.6),
    24: (308.6, -92.2)
}

BASE_GEN_DISPATCH = {
    30: 250.0,
    31: 677.4318,
    32: 650.0,
    33: 632.0,
    34: 508.0,
    35: 650.0001,
    36: 560.0001,
    37: 540.0001,
    38: 829.9998,
    39: 1000.0
}

DISPATCH_VARIATIONS = {
    1: {30: 1.00, 31: 1.00, 32: 1.00, 33: 1.00, 34: 1.00,
        35: 1.00, 36: 1.00, 37: 1.00, 38: 1.00},
    2: {30: 1.15, 31: 1.10, 32: 1.10, 33: 0.95, 34: 0.90,
        35: 0.90, 36: 0.90, 37: 0.90, 38: 0.90},
    3: {30: 0.90, 31: 0.90, 32: 0.90, 33: 1.15, 34: 1.15,
        35: 1.10, 36: 0.90, 37: 0.90, 38: 0.90},
    4: {30: 0.90, 31: 0.90, 32: 0.90, 33: 0.90, 34: 0.90,
        35: 0.90, 36: 1.15, 37: 1.15, 38: 1.10},
    5: {30: 1.10, 31: 0.95, 32: 1.05, 33: 0.95, 34: 1.05,
        35: 0.95, 36: 1.05, 37: 0.95, 38: 1.05}
}

DISPATCH_CATEGORY = {1: "D1", 2: "D2", 3: "D3", 4: "D4", 5: "D5"}

# Dataset TSI window (same as compute_tsi() in the dataset generator).
TSI_START_TIME = 1.00
TSI_END_TIME = 5.00


# ============================================================
# INPUT CHECKS
# ============================================================

# Any load level is allowed (e.g. 103 %). The load scaling and the
# dispatch normalisation work for any value.
if LOAD_LEVEL <= 0:
    raise ValueError("LOAD_LEVEL must be positive (got {})".format(LOAD_LEVEL))

# The model was trained on 80-120 %. Outside that range the model
# is extrapolating, so flag it (the PSS/E run itself still goes ahead).
if not (min(LOAD_LEVELS) <= LOAD_LEVEL <= max(LOAD_LEVELS)):
    print("WARNING: LOAD_LEVEL {} % is outside the training range {}-{} %".format(
        LOAD_LEVEL, min(LOAD_LEVELS), max(LOAD_LEVELS)))

if GENERATOR_DISPATCH not in DISPATCH_VARIATIONS:
    raise ValueError(
        "GENERATOR_DISPATCH must be 1-5 (got {})".format(GENERATOR_DISPATCH)
    )

if REF_BUS not in MONITOR_GEN_BUSES:
    raise ValueError("G{} must be in MONITOR_GEN_BUSES: it is the angle reference".format(REF_BUS))

if FINAL_TIME < TSI_END_TIME:
    raise ValueError("FINAL_TIME must be >= {} s for the dataset TSI window".format(TSI_END_TIME))

BASE_NAME = "L{}_{}_fault_{}_{}_ckt{}".format(
    LOAD_LEVEL,
    DISPATCH_CATEGORY[GENERATOR_DISPATCH],
    FAULT_FROM_BUS, FAULT_TO_BUS, FAULT_CKT
)
OUT_FILE = os.path.join(FOLDER, BASE_NAME + OUT_EXT)
CSV_FILE = os.path.join(FOLDER, BASE_NAME + "_relangles.csv")


# ============================================================
# LOAD SCENARIO  (same as dataset: uniform scaling of P and Q)
# ============================================================

def generate_load_scenario(load_level):

    scale = load_level / 100.0

    final_loads = {}
    for bus in BASE_LOADS:
        base_P, base_Q = BASE_LOADS[bus]
        final_loads[bus] = (base_P * scale, base_Q * scale)

    total_P = sum(final_loads[b][0] for b in final_loads)
    return final_loads, total_P


# ============================================================
# GENERATOR DISPATCH  (same as dataset)
# Non-reference generators: base x factor, normalised so their
# total = base non-ref total x load level. G39 (swing) balances.
# ============================================================

def generate_generator_dispatch(load_level, dispatch_number):

    factors = DISPATCH_VARIATIONS[dispatch_number]
    non_ref = [b for b in GEN_BUSES if b != REF_BUS]

    target_total = sum(BASE_GEN_DISPATCH[b] for b in non_ref) * load_level / 100.0

    raw = {b: BASE_GEN_DISPATCH[b] * factors[b] for b in non_ref}
    norm = target_total / sum(raw.values())

    dispatch = {b: raw[b] * norm for b in non_ref}
    dispatch[REF_BUS] = BASE_GEN_DISPATCH[REF_BUS]
    return dispatch


def apply_load_scenario(load_data):

    for bus in load_data:
        P, Q = load_data[bus]
        ierr = psspy.load_chng_4(
            bus, r""" 1""",
            [_i, _i, _i, _i, _i, _i],
            [P, Q, _f, _f, _f, _f]
        )
        if ierr != 0:
            print("WARNING: load change failed at bus {} | ierr={}".format(bus, ierr))


def apply_generator_dispatch(dispatch_data):

    for bus in dispatch_data:
        ierr = psspy.machine_chng_2(
            bus, r"""1""",
            [_i, _i, _i, _i, _i, _i],
            [dispatch_data[bus]] + [_f] * 16
        )
        if ierr != 0:
            raise RuntimeError(
                "Generator dispatch change failed at bus {} | ierr={}".format(bus, ierr)
            )


def solve_power_flow(stage):

    ierr = psspy.fnsl([0, 0, 0, 1, 1, 0, 99, 0])
    if ierr != 0:
        raise RuntimeError("Power flow error ({}) | ierr={}".format(stage, ierr))

    # fnsl can return 0 without converging; warn so it is not missed.
    if psspy.solved() != 0:
        print("WARNING: power flow did not converge ({})".format(stage))


# ============================================================
# CASE PREPARATION  (same sequence as fresh_case() in the dataset)
# ============================================================

def prepare_case(load_data, gen_dispatch):

    ierr = psspy.case(SAV_FILE)
    if ierr != 0:
        raise RuntimeError("Could not load SAV file")

    solve_power_flow("base case")

    apply_load_scenario(load_data)
    solve_power_flow("after load change")

    # The dataset applies the dispatch twice with a power flow after
    # each; kept identical so the pre-fault state matches exactly.
    apply_generator_dispatch(gen_dispatch)
    solve_power_flow("after dispatch (1)")

    apply_generator_dispatch(gen_dispatch)
    solve_power_flow("after dispatch (2)")

    psspy.conl(0, 1, 1, [0, 0], [100, 0, 0, 100])
    psspy.conl(0, 1, 2, [0, 0], [100, 0, 0, 100])
    psspy.conl(0, 1, 3, [0, 0], [100, 0, 0, 100])
    psspy.cong(0)
    psspy.ordr(0)
    psspy.fact()
    psspy.tysl(0)

    ierr = psspy.dyre_new([1, 1, 1, 1], DYR_FILE, "", "", "")
    if ierr != 0:
        raise RuntimeError("Could not load DYR file")


# ============================================================
# RELATIVE ANGLES: make G39 the angle reference for the channels
# ============================================================

def enable_relative_angles():

    # set_relang(switch, ref_bus, ref_machine_id): switch 1 = on.
    # ANGLE channels are then recorded as (machine angle - G39 angle).
    try:
        ierr = psspy.set_relang(1, REF_BUS, "1")
    except AttributeError:
        print("WARNING: psspy.set_relang not available in this PSS/E version.")
        return False

    if ierr != 0:
        print("WARNING: set_relang failed, ierr={}".format(ierr))
        return False

    return True


# ============================================================
# CHANNELS  (rotor angle first, then speed deviation)
# ============================================================

def setup_channels():

    try:
        psspy.delete_all_plot_channels()
    except:
        pass

    # Quantity 1 = rotor angle (deg, relative to G39 once set_relang
    # is on), 7 = speed deviation (pu).
    for b in MONITOR_GEN_BUSES:
        psspy.machine_array_channel([-1, 1, b], "1", "G{}_ANG_rel39".format(b))

    for b in MONITOR_GEN_BUSES:
        psspy.machine_array_channel([-1, 7, b], "1", "G{}_SPD".format(b))


def apply_line_fault(f, t, c):

    ierr = psspy.dist_branch_fault(f, t, c, 1, 345.0, [0.0, -0.2E+10])
    if ierr != 0:
        raise RuntimeError(
            "3PH line fault failed: {} - {} ckt {} | ierr={}".format(f, t, c, ierr)
        )


# ============================================================
# RUN
# ============================================================

load_data, total_load = generate_load_scenario(LOAD_LEVEL)
gen_dispatch = generate_generator_dispatch(LOAD_LEVEL, GENERATOR_DISPATCH)

print("\n==========================================")
print("PSS/E LINE-FAULT VALIDATION RUN")
print("==========================================")
print("Load level   : {} %  (total load {} MW)".format(LOAD_LEVEL, round(total_load, 3)))
print("Dispatch     : {}".format(DISPATCH_CATEGORY[GENERATOR_DISPATCH]))
print("Faulted line : {} - {} ckt {}".format(FAULT_FROM_BUS, FAULT_TO_BUS, FAULT_CKT))
print("Fault        : 3PH at {} s, line tripped at {} s".format(FAULT_TIME, CLEAR_TIME))
print("Final time   : {} s".format(FINAL_TIME))
print("Angle ref    : G{}".format(REF_BUS))
print("==========================================")

prepare_case(load_data, gen_dispatch)

# Pre-fault generator output: compare with Pg30..Pg39 of the
# matching dataset row to confirm the operating point is the same.
print("\nPre-fault generation (compare with dataset Pg columns):")
for b in GEN_BUSES:
    ierr, p = psspy.macdat(b, "1", "P")
    print("  Pg{} = {} MW".format(b, round(p, 4) if ierr == 0 else "n/a"))

relang_on = enable_relative_angles()

setup_channels()

ierr = psspy.strt_2([0, 0], OUT_FILE)
if ierr != 0:
    raise RuntimeError("Dynamic simulation could not start, ierr={}".format(ierr))

print("\nRunning pre-fault to {} s...".format(FAULT_TIME))
psspy.run(0, FAULT_TIME, 1, 1, 1)

print("Applying 3PH fault...")
apply_line_fault(FAULT_FROM_BUS, FAULT_TO_BUS, FAULT_CKT)

print("Running fault-on period to {} s...".format(CLEAR_TIME))
psspy.run(0, CLEAR_TIME, 1, 1, 1)

print("Tripping line to clear the fault...")
ierr = psspy.dist_branch_trip(FAULT_FROM_BUS, FAULT_TO_BUS, FAULT_CKT)
if ierr != 0:
    raise RuntimeError("Line trip failed, ierr={}".format(ierr))

print("Running post-fault to {} s...".format(FINAL_TIME))
psspy.run(0, FINAL_TIME, 1, 1, 1)


# ============================================================
# READ BACK AND BUILD ANGLES RELATIVE TO G39
#
# delta_rel = channel(Gi) - channel(G39).
# If set_relang worked, the G39 channel is ~0 and this changes
# nothing; if it did not, this subtraction makes them relative.
# Either way the numbers below are relative to G39.
# ============================================================

title, chanid, ch = dyntools.CHNF(OUT_FILE).get_data()
time_data = ch["time"]

n = len(MONITOR_GEN_BUSES)
ang_ch = {b: ch[i + 1] for i, b in enumerate(MONITOR_GEN_BUSES)}
spd_ch = {b: ch[i + 1 + n] for i, b in enumerate(MONITOR_GEN_BUSES)}

ref = ang_ch[REF_BUS]
rel = {b: [ang_ch[b][k] - ref[k] for k in range(len(time_data))] for b in MONITOR_GEN_BUSES}

# Did PSS/E record the channels relative to G39?
g39_peak = max(abs(v) for v in ref)
plots_relative = g39_peak < 1e-3

print("\n==========================================")
if plots_relative:
    print("CHECK: G39 angle channel stays at 0 -> the .outx angle")
    print("       channels ARE relative to G39. Plot them directly.")
else:
    print("CHECK: G39 angle channel is NOT 0 (peak {} deg) ->".format(round(g39_peak, 3)))
    print("       the .outx angle channels are NOT relative to G39.")
    print("       Use the CSV below for relative-angle plots.")
print("==========================================")

# Backup: relative angles to CSV (time + one column per generator).
if sys.version_info[0] >= 3:
    fcsv = open(CSV_FILE, "w", newline="")
else:
    fcsv = open(CSV_FILE, "wb")
with fcsv:
    w = csv.writer(fcsv)
    w.writerow(["time_s"] + ["G{}_rel39_deg".format(b) for b in MONITOR_GEN_BUSES])
    for k, t in enumerate(time_data):
        w.writerow([t] + [rel[b][k] for b in MONITOR_GEN_BUSES])


# ============================================================
# 1) DATASET LABELS -- exactly as the dataset generator computes them:
#    MaxAngle = max |delta_Gi - delta_G39| over 1.00-5.00 s
#    TSI = (360 - MaxAngle) / (360 + MaxAngle) * 100, stable if TSI > 0
#    These are the Stable_G30..Stable_G39 values the model predicts.
# ============================================================

tsi_window = [k for k, t in enumerate(time_data) if TSI_START_TIME <= t <= TSI_END_TIME]

print("\n==========================================")
print("DATASET LABELS  (relative to G{}, t = {}-{} s)".format(REF_BUS, TSI_START_TIME, TSI_END_TIME))
print("==========================================")
print("{:<8}{:<16}{:<12}{:<10}".format("Gen", "MaxAngle(deg)", "TSI(%)", "Label"))
print("-" * 46)
for b in MONITOR_GEN_BUSES:
    md = max(abs(rel[b][k]) for k in tsi_window)
    tsi = (360.0 - md) / (360.0 + md) * 100.0
    label = "STABLE" if tsi > 0 else "UNSTABLE"
    print("{:<8}{:<16}{:<12}{:<10}".format(
        "G" + str(b), round(md, 4), round(tsi, 4), label))
print("-" * 46)


# ============================================================
# 2) PEAK / FINAL VALUES relative to G39, for reading off the plots.
#    In a stable case the relative angles settle to constant values
#    and the generator speeds converge.
# ============================================================

last_k = len(time_data) - 1
post = [k for k, t in enumerate(time_data) if t >= FAULT_TIME]

print("\n==========================================")
print("RELATIVE TO G{}  (t >= {} s)".format(REF_BUS, FAULT_TIME))
print("==========================================")
print("{:<8}{:<20}{:<20}{:<20}".format(
    "Gen", "Max |rel angle|(deg)", "Final rel angle(deg)", "Final spd dev(pu)"))
print("-" * 68)

for b in MONITOR_GEN_BUSES:
    peak_rel = max(abs(rel[b][k]) for k in post)
    print("{:<8}{:<20}{:<20}{:<20}".format(
        "G" + str(b), round(peak_rel, 3), round(rel[b][last_k], 3),
        round(spd_ch[b][last_k], 6)))

print("-" * 68)
print("\nChannel file (open in PSS/E to plot):")
print(OUT_FILE)
print("Relative angles (CSV backup):")
print(CSV_FILE)
print("==========================================\n")
