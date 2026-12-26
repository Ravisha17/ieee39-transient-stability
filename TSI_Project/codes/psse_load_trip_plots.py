# ============================================================
# PSS/E VALIDATION RUN -- LOAD-BUS TRIP  ->  CHANNEL PLOT FILE
#
# Reproduces ONE load-bus-trip scenario in PSS/E so its rotor angle
# and speed deviation plots can be compared with the ML model:
#
#   operating condition = LOAD_LEVEL (%) + GENERATOR_DISPATCH (D1-D5)
#   contingency         = one or two load buses tripped at TRIP_TIME
#                         (no fault, same as the dataset)
#
# Same as the dataset, the trip uses dist_bus_trip(): the bus AND
# every branch connected to it are disconnected (a bus outage, not
# just the load). Case preparation is copied from the main dataset
# generator, so the starting operating point matches the dataset.
#
# Output: one channel file per run, e.g.
#   L100_D1_loadtrip_16.outx       (single trip)
#   L100_D1_loadtrip_16_20.outx    (double trip)
# Open in PSS/E: File > Open > the file > right-click a channel >
# New Plot / Add to Plot.
#   G<bus>_ANG : rotor angle (deg)
#   G<bus>_SPD : speed deviation (pu)
#   V<bus>     : bus voltage (pu)
#
# The console also prints the dataset's own per-generator TSI and
# STABLE/UNSTABLE labels (Stable_G30..Stable_G39), so the PSS/E result
# can be compared directly with what the model predicts.
# ============================================================

import sys
import os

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
LOAD_LEVEL = 108          # any value in %, e.g. 103 (training range 80-120)
GENERATOR_DISPATCH = 1    # 1-5  ->  D1-D5

# --- Load bus(es) to trip ---
# One bus for a single trip, two for a double trip, e.g. [16] or [16, 20].
# Must be one of the dataset's 12 load buses:
#   3, 4, 7, 8, 12, 15, 16, 18, 20, 21, 23, 24
TRIP_LOAD_BUSES = [18]

# --- Timing: keep identical to the dataset generator ---
TRIP_TIME = 1.00          # bus(es) tripped
FINAL_TIME = 5.00         # must be >= 5.00 for the dataset TSI window

# --- What to record ---
# Keep all 10 generators (and G39 in particular) to get the dataset TSI.
MONITOR_GEN_BUSES = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39]

# Buses to watch for voltage collapse. Set to [] to skip.
MONITOR_VOLT_BUSES = [4, 8, 16, 20, 23, 25]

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

LOAD_BUSES = sorted(BASE_LOADS.keys())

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

# All 46 branches (lines + transformers), copied from the dataset.
# Used only to work out which generators get cut off from the rest
# of the grid when a bus is tripped.
BRANCHES = [
    (1, 2), (1, 39), (2, 3), (2, 25), (3, 4), (3, 18), (4, 5), (4, 14),
    (5, 6), (5, 8), (6, 7), (6, 11), (7, 8), (8, 9), (9, 39), (10, 11),
    (10, 13), (13, 14), (14, 15), (15, 16), (16, 17), (16, 19), (16, 21),
    (16, 24), (17, 18), (17, 27), (21, 22), (22, 23), (23, 24), (25, 26),
    (26, 27), (26, 28), (26, 29), (28, 29),
    (2, 30), (6, 31), (10, 32), (11, 12), (12, 13), (19, 20), (19, 33),
    (20, 34), (22, 35), (23, 36), (25, 37), (29, 38)
]

# Dataset TSI window (same as compute_tsi() in the dataset generator).
TSI_START_TIME = 1.00
TSI_END_TIME = 5.00


# ============================================================
# INPUT CHECKS
# ============================================================

if LOAD_LEVEL <= 0:
    raise ValueError("LOAD_LEVEL must be positive (got {})".format(LOAD_LEVEL))

if not (min(LOAD_LEVELS) <= LOAD_LEVEL <= max(LOAD_LEVELS)):
    print("WARNING: LOAD_LEVEL {} % is outside the training range {}-{} %".format(
        LOAD_LEVEL, min(LOAD_LEVELS), max(LOAD_LEVELS)))

if GENERATOR_DISPATCH not in DISPATCH_VARIATIONS:
    raise ValueError("GENERATOR_DISPATCH must be 1-5 (got {})".format(GENERATOR_DISPATCH))

if len(TRIP_LOAD_BUSES) not in (1, 2) or len(set(TRIP_LOAD_BUSES)) != len(TRIP_LOAD_BUSES):
    raise ValueError(
        "TRIP_LOAD_BUSES must hold one bus or two different buses (got {})".format(TRIP_LOAD_BUSES)
    )

for b in TRIP_LOAD_BUSES:
    if b not in LOAD_BUSES:
        raise ValueError("Bus {} is not one of the dataset load buses {}".format(b, LOAD_BUSES))

if FINAL_TIME < TSI_END_TIME:
    raise ValueError("FINAL_TIME must be >= {} s for the dataset TSI window".format(TSI_END_TIME))

OUT_FILE = os.path.join(
    FOLDER,
    "L{}_{}_loadtrip_{}{}".format(
        LOAD_LEVEL,
        DISPATCH_CATEGORY[GENERATOR_DISPATCH],
        "_".join(str(b) for b in TRIP_LOAD_BUSES),
        OUT_EXT
    )
)


# ============================================================
# WHICH GENERATORS GET ISLANDED BY THE BUS TRIP?
# Remove the tripped buses from the network graph and find the
# generators no longer connected to G39's bus. An islanded machine
# has no path to the main grid, so it will drift away regardless,
# and the dataset TSI will mark it unstable.
# ============================================================

def islanded_generators(tripped):

    adj = {}
    for a, b in BRANCHES:
        if a in tripped or b in tripped:
            continue
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    seen = set([REF_BUS])
    stack = [REF_BUS]
    while stack:
        x = stack.pop()
        for y in adj.get(x, []):
            if y not in seen:
                seen.add(y)
                stack.append(y)

    return [g for g in GEN_BUSES if g not in seen]


ISLANDED = islanded_generators(set(TRIP_LOAD_BUSES))


# ============================================================
# LOAD SCENARIO / DISPATCH  (same as dataset)
# ============================================================

def generate_load_scenario(load_level):

    scale = load_level / 100.0

    final_loads = {}
    for bus in BASE_LOADS:
        base_P, base_Q = BASE_LOADS[bus]
        final_loads[bus] = (base_P * scale, base_Q * scale)

    total_P = sum(final_loads[b][0] for b in final_loads)
    return final_loads, total_P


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

    if psspy.solved() != 0:
        print("WARNING: power flow did not converge ({})".format(stage))


def prepare_case(load_data, gen_dispatch):

    ierr = psspy.case(SAV_FILE)
    if ierr != 0:
        raise RuntimeError("Could not load SAV file")

    solve_power_flow("base case")

    apply_load_scenario(load_data)
    solve_power_flow("after load change")

    # Dispatch applied twice with a power flow after each, as in the dataset.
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
# CHANNELS  (rotor angles, speed deviations, bus voltages)
# ============================================================

def setup_channels():

    try:
        psspy.delete_all_plot_channels()
    except:
        pass

    for b in MONITOR_GEN_BUSES:
        psspy.machine_array_channel([-1, 1, b], "1", "G{}_ANG".format(b))

    for b in MONITOR_GEN_BUSES:
        psspy.machine_array_channel([-1, 7, b], "1", "G{}_SPD".format(b))

    for b in MONITOR_VOLT_BUSES:
        ierr = psspy.voltage_channel([-1, -1, -1, b], "V{}".format(b))
        if ierr != 0:
            print("WARNING: could not add voltage channel for bus {} | ierr={}".format(b, ierr))


# ============================================================
# RUN
# ============================================================

load_data, total_load = generate_load_scenario(LOAD_LEVEL)
gen_dispatch = generate_generator_dispatch(LOAD_LEVEL, GENERATOR_DISPATCH)

print("\n==========================================")
print("PSS/E LOAD-BUS TRIP VALIDATION RUN")
print("==========================================")
print("Load level   : {} %  (total load {} MW)".format(LOAD_LEVEL, round(total_load, 3)))
print("Dispatch     : {}".format(DISPATCH_CATEGORY[GENERATOR_DISPATCH]))
print("Tripped buses: {}  ({} trip, bus + all its branches)".format(
    ", ".join("BUS_{}".format(b) for b in TRIP_LOAD_BUSES),
    "single" if len(TRIP_LOAD_BUSES) == 1 else "double"))
print("Tripped load : {} MW".format(
    round(sum(load_data[b][0] for b in TRIP_LOAD_BUSES), 3)))
print("Trip time    : {} s (no fault)".format(TRIP_TIME))
print("Final time   : {} s".format(FINAL_TIME))
if ISLANDED:
    print("NOTE: this trip cuts {} off from the main grid".format(
        ", ".join("G{}".format(g) for g in ISLANDED)))
print("==========================================")

prepare_case(load_data, gen_dispatch)

# Pre-contingency generator output: compare with Pg30..Pg39 of the
# matching dataset row to confirm the operating point is the same.
print("\nPre-trip generation (compare with dataset Pg columns):")
for b in GEN_BUSES:
    ierr, p = psspy.macdat(b, "1", "P")
    print("  Pg{} = {} MW".format(b, round(p, 4) if ierr == 0 else "n/a"))

setup_channels()

ierr = psspy.strt_2([0, 0], OUT_FILE)
if ierr != 0:
    raise RuntimeError("Dynamic simulation could not start, ierr={}".format(ierr))

print("\nRunning pre-trip to {} s...".format(TRIP_TIME))
psspy.run(0, TRIP_TIME, 1, 1, 1)

# Same as the dataset: disconnect the bus(es), no fault.
# For a double trip both are tripped at the same instant.
for b in TRIP_LOAD_BUSES:
    print("Tripping BUS_{}...".format(b))
    ierr = psspy.dist_bus_trip(b)
    if ierr != 0:
        raise RuntimeError("Bus trip failed at bus {}, ierr={}".format(b, ierr))

print("Running post-trip to {} s...".format(FINAL_TIME))
psspy.run(0, FINAL_TIME, 1, 1, 1)


# ============================================================
# RESULTS
# ============================================================

title, chanid, ch = dyntools.CHNF(OUT_FILE).get_data()
time_data = ch["time"]

n = len(MONITOR_GEN_BUSES)
ang_ch = {b: ch[i + 1] for i, b in enumerate(MONITOR_GEN_BUSES)}
spd_ch = {b: ch[i + 1 + n] for i, b in enumerate(MONITOR_GEN_BUSES)}

pre_idx = max(k for k, t in enumerate(time_data) if t <= TRIP_TIME)
post = [k for k, t in enumerate(time_data) if t >= TRIP_TIME]
tsi_window = [k for k, t in enumerate(time_data) if TSI_START_TIME <= t <= TSI_END_TIME]
last_k = len(time_data) - 1

# ------------------------------------------------------------
# 1) Dataset labels: per-generator TSI exactly as in the dataset
#    generator -- max |delta_Gi - delta_G39| over 1.00-5.00 s,
#    TSI = (360 - max) / (360 + max) * 100, stable if TSI > 0.
#    These are the Stable_G30..Stable_G39 values the model predicts.
# ------------------------------------------------------------

print("\n==========================================")
print("DATASET LABELS  (G39-referenced, t = {}-{} s)".format(TSI_START_TIME, TSI_END_TIME))
print("==========================================")

if REF_BUS not in MONITOR_GEN_BUSES:
    print("G{} is not monitored; cannot compute the dataset TSI.".format(REF_BUS))
else:
    ref = ang_ch[REF_BUS]
    print("{:<8}{:<16}{:<12}{:<10}".format("Gen", "MaxAngle(deg)", "TSI(%)", "Label"))
    print("-" * 46)
    for b in MONITOR_GEN_BUSES:
        md = max(abs(ang_ch[b][k] - ref[k]) for k in tsi_window)
        tsi = (360.0 - md) / (360.0 + md) * 100.0
        label = "STABLE" if tsi > 0 else "UNSTABLE"
        note = "  (islanded)" if b in ISLANDED else ""
        print("{:<8}{:<16}{:<12}{:<10}{}".format(
            "G" + str(b), round(md, 4), round(tsi, 4), label, note))
    print("-" * 46)

# ------------------------------------------------------------
# 2) Peak values and final speed, as read off the PSS/E plots.
#    Angle swing is relative to each machine's own pre-trip angle.
#    Generators still connected to the main grid should end at
#    (nearly) the same speed if the system stays in step.
# ------------------------------------------------------------

print("\n==========================================")
print("PEAK / FINAL VALUES  (t >= {} s)".format(TRIP_TIME))
print("==========================================")
print("{:<8}{:<22}{:<22}{:<18}".format(
    "Gen", "Max angle swing(deg)", "Max |speed dev|(pu)", "Final spd dev(pu)"))
print("-" * 70)

for b in MONITOR_GEN_BUSES:
    swing = max(abs(ang_ch[b][k] - ang_ch[b][pre_idx]) for k in post)
    peak_spd = max(abs(spd_ch[b][k]) for k in post)
    note = "  (islanded)" if b in ISLANDED else ""
    print("{:<8}{:<22}{:<22}{:<18}{}".format(
        "G" + str(b), round(swing, 3), round(peak_spd, 6),
        round(spd_ch[b][last_k], 6), note))

connected = [b for b in MONITOR_GEN_BUSES if b not in ISLANDED]
if len(connected) >= 2:
    final = [spd_ch[b][last_k] for b in connected]
    print("-" * 70)
    print("Grid-connected generators at t = {} s:".format(round(time_data[last_k], 3)))
    print("  Average speed deviation : {} pu".format(round(sum(final) / len(final), 6)))
    print("  Spread (max - min)      : {} pu  (near 0 -> running together)".format(
        round(max(final) - min(final), 6)))

print("\nChannel file (open in PSS/E to plot):")
print(OUT_FILE)
print("==========================================\n")
