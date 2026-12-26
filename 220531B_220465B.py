# ============================================================
# IEEE 39-BUS TRANSIENT STABILITY DATASET GENERATOR
#
# 45 OPERATING CONDITIONS
#   80%, 85%, 90%, 95%, 100%, 105%, 110%, 115%, 120%
#   Each load level x 5 generator dispatch variations
#
# For every operating condition:
#
#   12 single load-bus trips        (NO FAULT)
#   66 double load-bus trips        (NO FAULT)
#   46 transmission-line trips      (3PH fault + LINE TRIP at 1.30 s)
#   9 single generator trips       (NO FAULT)
#   36 double generator trips       (NO FAULT)
#
# Timing:
#   Contingency time = 1.00 s
#   Line 3PH fault -> line trip = 1.30 s
#   TSI maximum rotor-angle search window = 1.00-5.00 s
#
# Total:
#   45 x (12 + 66 + 46 + 9 + 36)
#   = 45 x 169
#   = 7,605 simulations
# ============================================================


import sys
import csv
import time
import os
from itertools import combinations


# ============================================================
# PSS/E PATH
# ============================================================

sys.path.insert(
    0,
    r"C:\Program Files\PTI\PSSE36\36.5\PSSBIN"
)

sys.path.insert(
    0,
    r"C:\Program Files\PTI\PSSE36\36.5\PSSPY314"
)


import psspy
import dyntools


# ============================================================
# INITIALIZE PSS/E
# ============================================================

try:
    psspy.pssehalt_2()
except:
    pass


psspy.psseinit(150)


# ============================================================
# FILES
# ============================================================

FOLDER = (
    r"F:\ACADEMICS\Sem 7\Data Analytics\39Bus"
)


SAV_FILE = os.path.join(
    FOLDER,
    "IEEE39Bus.sav"
)


DYR_FILE = os.path.join(
    FOLDER,
    "IEEE39BusPowerSystem.dyr"
)


OUT_FILE = os.path.join(
    FOLDER,
    "temp_run.out"
)


CSV_FILE = os.path.join(
    FOLDER,
    "IEEE_TSInew.csv"
)


# ============================================================
# LOAD BUSES AND BASE LOADS
#
# From your PSS/E case
#
# P = MW
# Q = Mvar
# ============================================================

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


# ============================================================
# BASE TOTAL LOAD
# ============================================================

BASE_TOTAL_P = sum(
    BASE_LOADS[b][0]
    for b in BASE_LOADS
)


print("\n==========================================")
print("BASE ACTIVE LOAD")
print("==========================================")

print(
    "Base load =",
    round(BASE_TOTAL_P, 3),
    "MW"
)


# ============================================================
# LOAD LEVELS
# ============================================================
# Three total-load operating levels are retained.
# The spatial load distribution is NOT varied.
# ============================================================

LOAD_LEVELS = [
    80, 85, 90, 95, 100, 105, 110, 115, 120
]


# ============================================================
# BASE GENERATOR DISPATCH
# ============================================================
# Base 100% operating-point dispatch obtained from the user's
# PSS/E dispatch recording / base case.
#
# G39 is the reference (swing) generator and is left to balance
# the system after the non-reference generators are dispatched.
# ============================================================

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


# ============================================================
# FIVE GENERATOR DISPATCH VARIATIONS
# ============================================================
# Each dispatch redistributes generation among G30-G38.
# G39 remains the swing/reference generator.
#
# Factors are applied to the NON-REFERENCE generators and then
# normalized so that their total active generation remains equal
# to the base non-reference generation at that load level.
#
# Therefore:
#   - load spatial distribution stays unchanged
#   - total system load is controlled by LOAD_LEVEL
#   - generator dispatch is the operating-condition variation
#   - G39 supplies the remaining power-flow mismatch
# ============================================================

DISPATCH_VARIATIONS = {

    # D1: Base-like dispatch
    1: {
        30: 1.00, 31: 1.00, 32: 1.00, 33: 1.00,
        34: 1.00, 35: 1.00, 36: 1.00, 37: 1.00,
        38: 1.00
     },

    # D2: More generation from G30-G32
    2: {
        30: 1.15, 31: 1.10, 32: 1.10, 33: 0.95,
        34: 0.90, 35: 0.90, 36: 0.90, 37: 0.90,
        38: 0.90
    },

    # D3: More generation from G33-G35
    3: {
        30: 0.90, 31: 0.90, 32: 0.90, 33: 1.15,
        34: 1.15, 35: 1.10, 36: 0.90, 37: 0.90,
        38: 0.90
    },

    # D4: More generation from G36-G38
    4: {
        30: 0.90, 31: 0.90, 32: 0.90, 33: 0.90,
        34: 0.90, 35: 0.90, 36: 1.15, 37: 1.15,
        38: 1.10
    },

    # D5: Mixed generation redistribution
    5: {
        30: 1.10, 31: 0.95, 32: 1.05, 33: 0.95,
        34: 1.05, 35: 0.95, 36: 1.05, 37: 0.95,
        38: 1.05
    }
}


# Human-readable categorical label for ML use.
DISPATCH_CATEGORY = {
    1: "D1",
    2: "D2",
    3: "D3",
    4: "D4",
    5: "D5"
}


# ============================================================
# LOAD SCENARIO
# ============================================================
# Load buses keep the original IEEE-39 spatial distribution.
# Only the overall load level changes.
# ============================================================

def generate_load_scenario(load_level):

    target_P = (
        BASE_TOTAL_P
        * load_level
        / 100.0
    )

    scale = target_P / BASE_TOTAL_P

    final_loads = {}

    for bus in BASE_LOADS:

        base_P = BASE_LOADS[bus][0]
        base_Q = BASE_LOADS[bus][1]

        final_P = base_P * scale

        # Preserve local power factor.
        local_factor = (
            final_P / base_P
            if base_P != 0
            else 0
        )

        final_Q = base_Q * local_factor

        final_loads[bus] = (
            final_P,
            final_Q
        )

    final_total_P = sum(
        final_loads[b][0]
        for b in final_loads
    )

    return (
        final_loads,
        final_total_P
    )


# ============================================================
# GENERATOR DISPATCH SCENARIO
# ============================================================

def generate_generator_dispatch(load_level, dispatch_number):

    factors = DISPATCH_VARIATIONS[dispatch_number]

    non_ref_buses = [
        b for b in GEN_BUSES
        if b != REF_BUS
    ]

    # Scale the base non-reference dispatch with the load level.
    # The swing generator is NOT included in this calculation.
    base_non_ref_total = sum(
        BASE_GEN_DISPATCH[b]
        for b in non_ref_buses
    )

    target_non_ref_total = (
        base_non_ref_total
        * load_level
        / 100.0
    )

    raw_dispatch = {}

    for bus in non_ref_buses:
        raw_dispatch[bus] = (
            BASE_GEN_DISPATCH[bus]
            * factors[bus]
        )

    raw_total = sum(raw_dispatch.values())

    normalization_factor = (
        target_non_ref_total / raw_total
    )

    dispatch = {}

    for bus in non_ref_buses:
        dispatch[bus] = (
            raw_dispatch[bus]
            * normalization_factor
        )

    # G39 is the swing/reference generator.
    # Set its initial dispatch to the base value; PSS/E power flow
    # will subsequently adjust the swing generator to balance the case.
    dispatch[REF_BUS] = BASE_GEN_DISPATCH[REF_BUS]

    return dispatch


# ============================================================
# APPLY GENERATOR DISPATCH
# ============================================================

# ============================================================
# ALL BUSES
# ============================================================

ALL_BUSES = list(
    range(1, 40)
)


# ============================================================
# GENERATOR BUSES
# ============================================================

GEN_BUSES = [
    30,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39
]


# ============================================================
# REFERENCE GENERATOR
# ============================================================

REF_BUS = 39


# ============================================================
# BRANCH LIST
# ============================================================

LINE_BRANCHES = [

    # Transmission lines

    (1, 2, "1"),
    (1, 39, "1"),
    (2, 3, "1"),
    (2, 25, "1"),
    (3, 4, "1"),
    (3, 18, "1"),
    (4, 5, "1"),
    (4, 14, "1"),
    (5, 6, "1"),
    (5, 8, "1"),
    (6, 7, "1"),
    (6, 11, "1"),
    (7, 8, "1"),
    (8, 9, "1"),
    (9, 39, "1"),
    (10, 11, "1"),
    (10, 13, "1"),
    (13, 14, "1"),
    (14, 15, "1"),
    (15, 16, "1"),
    (16, 17, "1"),
    (16, 19, "1"),
    (16, 21, "1"),
    (16, 24, "1"),
    (17, 18, "1"),
    (17, 27, "1"),
    (21, 22, "1"),
    (22, 23, "1"),
    (23, 24, "1"),
    (25, 26, "1"),
    (26, 27, "1"),
    (26, 28, "1"),
    (26, 29, "1"),
    (28, 29, "1"),

    # Transformers

    (2, 30, "1"),
    (6, 31, "1"),
    (10, 32, "1"),
    (11, 12, "1"),
    (12, 13, "1"),
    (19, 20, "1"),
    (19, 33, "1"),
    (20, 34, "1"),
    (22, 35, "1"),
    (23, 36, "1"),
    (25, 37, "1"),
    (29, 38, "1")

]


# ============================================================
# FAULT SETTINGS
#
# Only transmission-line contingencies use a fault.
# Only 3-phase faults are used.
# Load-bus and generator contingencies have NO fault.
# ============================================================
FAULT_TYPE_LABEL = "3PH"
FAULT_TYPE_CODE = "3phase"

# One and only one line-fault clearing / line-trip time
CLEAR_TIME = 1.30

# FAULT / CONTINGENCY TIMING
# ============================================================
FAULT_TIME = 1.00
FINAL_TIME = 5.0


# ============================================================
# CONTINGENCY BUS LISTS
# ============================================================
# Only these 12 buses are treated as load-bus contingencies.
LOAD_BUSES = list(BASE_LOADS.keys())

# CSV HEADER
# ============================================================

header = [

    "ScenarioID",

    "LoadLevel",

    "GeneratorDispatch",

    "DispatchCategory",

    "TotalLoadMW",

    "ContingencyType",

    "FaultType",

    "PostFaultAction",

    "ContingencyLocation",

    "TripTime",

    "FaultDuration",


    # Voltage

    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
    "V7",
    "V8",
    "V9",
    "V10",

    "V11",
    "V12",
    "V13",
    "V14",
    "V15",
    "V16",
    "V17",
    "V18",
    "V19",
    "V20",

    "V21",
    "V22",
    "V23",
    "V24",
    "V25",
    "V26",
    "V27",
    "V28",
    "V29",
    "V30",

    "V31",
    "V32",
    "V33",
    "V34",
    "V35",
    "V36",
    "V37",
    "V38",
    "V39",


    # Pg

    "Pg30",
    "Pg31",
    "Pg32",
    "Pg33",
    "Pg34",
    "Pg35",
    "Pg36",
    "Pg37",
    "Pg38",
    "Pg39",


    # Qg

    "Qg30",
    "Qg31",
    "Qg32",
    "Qg33",
    "Qg34",
    "Qg35",
    "Qg36",
    "Qg37",
    "Qg38",
    "Qg39",


    # Rotor angle

    "RotorAng30_rel",
    "RotorAng31_rel",
    "RotorAng32_rel",
    "RotorAng33_rel",
    "RotorAng34_rel",

    "RotorAng35_rel",
    "RotorAng36_rel",
    "RotorAng37_rel",
    "RotorAng38_rel",
    "RotorAng39_rel",


    # Speed deviation

    "SpdDev30",
    "SpdDev31",
    "SpdDev32",
    "SpdDev33",
    "SpdDev34",

    "SpdDev35",
    "SpdDev36",
    "SpdDev37",
    "SpdDev38",
    "SpdDev39",


    # Maximum relative rotor-angle separation used for TSI
    # The maximum is evaluated ONLY over t = 1.00 to 5.00 s.
    "MaxAngle_G30",
    "MaxAngle_G31",
    "MaxAngle_G32",
    "MaxAngle_G33",
    "MaxAngle_G34",
    "MaxAngle_G35",
    "MaxAngle_G36",
    "MaxAngle_G37",
    "MaxAngle_G38",
    "MaxAngle_G39",

    # TSI (Transient Stability Index)

    "TSI_G30",
    "TSI_G31",
    "TSI_G32",
    "TSI_G33",
    "TSI_G34",

    "TSI_G35",
    "TSI_G36",
    "TSI_G37",
    "TSI_G38",
    "TSI_G39",


    # Stability

    "Stable_G30",
    "Stable_G31",
    "Stable_G32",
    "Stable_G33",
    "Stable_G34",

    "Stable_G35",
    "Stable_G36",
    "Stable_G37",
    "Stable_G38",
    "Stable_G39"

]


# ============================================================
# CREATE CSV
# ============================================================

with open(
    CSV_FILE,
    "w",
    newline=""
) as f:

    csv.writer(f).writerow(
        header
    )


# ============================================================
# GENERATE LOAD SCENARIO
# ============================================================

def generate_load_scenario(
    load_level
):

    # Scale the ORIGINAL load distribution uniformly.
    # No load-distribution variations are used.
    scale = load_level / 100.0

    final_loads = {}

    for bus in BASE_LOADS:

        base_P = BASE_LOADS[bus][0]
        base_Q = BASE_LOADS[bus][1]

        final_loads[bus] = (
            base_P * scale,
            base_Q * scale
        )

    final_total_P = sum(
        final_loads[b][0]
        for b in final_loads
    )

    return (
        final_loads,
        final_total_P
    )


# ============================================================
# APPLY LOAD SCENARIO
# ============================================================

def apply_load_scenario(
    load_data
):


    for bus in load_data:

        P = load_data[bus][0]

        Q = load_data[bus][1]


        ierr = psspy.load_chng_7(

            bus,

            r""" 1""",

            [
                _i,
                _i,
                _i,
                _i,
                _i,
                _i,
                _i
            ],

            [
                P,
                Q,
                _f,
                _f,
                _f,
                _f,
                _f,
                _f
            ],

            _s,
            _s

        )


        if ierr != 0:

            print(
                "WARNING: load change failed at bus",
                bus,
                "error =",
                ierr
            )


# ============================================================
# APPLY GENERATOR DISPATCH VARIATION
# ============================================================

def apply_generator_dispatch(dispatch_data):

    # PSS/E 36 machine_chng_5 expects exactly 17 REAL values.
    # Only PGEN is changed; all other generator parameters are retained.
    for bus in dispatch_data:

        P = dispatch_data[bus]

        ierr = psspy.machine_chng_5(
            bus,
            r"""1""",
            [
                _i,
                _i,
                _i,
                _i,
                _i,
                _i,
                _i
            ],
            [
                P,
                _f,
                _f,
                _f,
                _f,
                _f,
                _f,
                _f,
                _f,
                _f,
                _f,
                _f,
                _f,
                _f,
                _f,
                _f,
                _f
            ],
            [
                _s,
                _s
            ]
        )

        if ierr != 0:
            raise RuntimeError(
                "Generator dispatch change failed at bus {} | ierr={}".format(
                    bus,
                    ierr
                )
            )

# ============================================================
# FRESH DYNAMIC CASE
# ============================================================

def fresh_case(
    load_data,
    generator_dispatch
):


    # --------------------------------------------------------
    # Load original case
    # --------------------------------------------------------

    ierr = psspy.case(
        SAV_FILE
    )


    if ierr != 0:

        raise RuntimeError(
            "Could not load SAV file"
        )


    # --------------------------------------------------------
    # Initial power flow
    # --------------------------------------------------------

    ierr = psspy.fnsl(
        [
            0,
            0,
            0,
            1,
            1,
            0,
            99,
            0
        ]
    )


    if ierr != 0:

        raise RuntimeError(
            "Base power flow did not converge"
        )


    # --------------------------------------------------------
    # Apply load scenario
    # --------------------------------------------------------

    apply_load_scenario(
        load_data
    )

    # --------------------------------------------------------
    # Power flow after load change
    # --------------------------------------------------------

    ierr = psspy.fnsl(
        [
            0,
            0,
            0,
            1,
            1,
            0,
            99,
            0
        ]
    )

    if ierr != 0:
        return False


    # --------------------------------------------------------
    # Apply generator dispatch AFTER the load-flow solution
    # --------------------------------------------------------

    apply_generator_dispatch(
        generator_dispatch
    )


    # --------------------------------------------------------
    # Power flow again after generator dispatch
    # --------------------------------------------------------

    ierr = psspy.fnsl(
        [
            0,
            0,
            0,
            1,
            1,
            0,
            99,
            0
        ]
    )


    if ierr != 0:

        return False


    # --------------------------------------------------------
    # Apply generator dispatch variation
    # --------------------------------------------------------

    apply_generator_dispatch(
        generator_dispatch
    )


    # --------------------------------------------------------
    # Power flow after generator dispatch change
    # --------------------------------------------------------

    ierr = psspy.fnsl(
        [
            0,
            0,
            0,
            1,
            1,
            0,
            99,
            0
        ]
    )


    if ierr != 0:

        return False


    # --------------------------------------------------------
    # Convert for dynamics
    # --------------------------------------------------------

    psspy.conl(
        0,
        1,
        1,
        [0,0],
        [100,0,0,100]
    )


    psspy.conl(
        0,
        1,
        2,
        [0,0],
        [100,0,0,100]
    )


    psspy.conl(
        0,
        1,
        3,
        [0,0],
        [100,0,0,100]
    )


    psspy.cong(
        0
    )


    psspy.ordr(
        0
    )


    psspy.fact()


    psspy.tysl(
        0
    )


    # --------------------------------------------------------
    # Dynamic models
    # --------------------------------------------------------

    ierr = psspy.dyre_new(
        [1,1,1,1],
        DYR_FILE,
        "",
        "",
        ""
    )


    if ierr != 0:

        raise RuntimeError(
            "Could not load DYR file"
        )


    return True


# ============================================================
# GET BUS VOLTAGE
# ============================================================

def get_v(bus):

    ierr, val = (
        psspy.busdat(
            bus,
            "PU"
        )
    )

    if ierr == 0:

        return val

    return 0


# ============================================================
# GET GENERATOR P
# ============================================================

def get_pg(bus):

    ierr, val = (
        psspy.macdat(
            bus,
            "1",
            "P"
        )
    )

    if ierr == 0:

        return val

    return 0


# ============================================================
# GET GENERATOR Q
# ============================================================

def get_qg(bus):

    ierr, val = (
        psspy.macdat(
            bus,
            "1",
            "Q"
        )
    )

    if ierr == 0:

        return val

    return 0


# ============================================================
# CHANNEL SETUP
# ============================================================

def setup_channels():


    try:

        psspy.delete_all_plot_channels()

    except:

        pass


    # --------------------------------------------------------
    # Rotor angle channels
    #
    # Channels 1-10
    # --------------------------------------------------------

    for b in GEN_BUSES:

        psspy.machine_array_channel(
            [-1,1,b],
            "1",
            "ANG"
        )


    # --------------------------------------------------------
    # Reference rotor angle
    #
    # Channel 11
    # --------------------------------------------------------

    psspy.machine_array_channel(
        [-1,1,REF_BUS],
        "1",
        "REF"
    )


    # --------------------------------------------------------
    # Speed deviation
    #
    # Channels 12-21
    # --------------------------------------------------------

    for b in GEN_BUSES:

        psspy.machine_array_channel(
            [-1,7,b],
            "1",
            "SPD"
        )


# ============================================================
# COMPUTE TSI FROM MAXIMUM ROTOR-ANGLE SEPARATION
# ============================================================

# TSI uses the maximum relative rotor-angle separation in the 1-5 s window.
def compute_tsi(ch, time_data):

    # ========================================================
    # TSI CALCULATION FROM THE MAXIMUM RELATIVE ROTOR ANGLE
    # ========================================================
    # G39 is the swing/reference generator.
    # Its rotor angle is used as the common reference.
    ref = ch[11]

    # The TSI is based on the maximum rotor-angle separation
    # observed from 1.00 s to 5.00 s after the simulation starts.
    # This captures the main transient response immediately after
    # the contingency while avoiding later steady-state behaviour.
    TSI_START_TIME = 1.00
    TSI_END_TIME = 5.00

    # Select only simulation samples in the 1-5 second window.
    # The time vector comes directly from the PSS/E .out file.
    sample_indices = [
        k for k, t in enumerate(time_data)
        if TSI_START_TIME <= t <= TSI_END_TIME
    ]

    if not sample_indices:
        raise RuntimeError(
            "No PSS/E samples found between 1.00 and 5.00 s for TSI calculation."
        )

    max_angle_values = []
    tsi_values = []
    stability = []

    # Channels 1-10 correspond to G30-G39.
    for i in range(1, 11):

        # ----------------------------------------------------
        # STEP 1: Calculate relative rotor-angle separation
        # ----------------------------------------------------
        # delta_rel(t) = delta_Gi(t) - delta_G39(t)
        #
        # STEP 2: Find the maximum ABSOLUTE separation only
        #         within the 1.00-5.00 s TSI window.
        # ----------------------------------------------------
        md = max(
            abs(ch[i][k] - ref[k])
            for k in sample_indices
        )

        max_angle_values.append(round(md, 4))

        # ----------------------------------------------------
        # STEP 3: Convert maximum angle separation to TSI.
        #
        # TSI (%) = ((360 - delta_max) /
        #            (360 + delta_max)) * 100
        #
        # delta_max < 360 deg  -> TSI > 0 -> stable
        # delta_max = 360 deg  -> TSI = 0 -> stability boundary
        # delta_max > 360 deg  -> TSI < 0 -> unstable
        # ----------------------------------------------------
        tsi = round(
            ((360.0 - md) / (360.0 + md)) * 100.0,
            4
        )

        tsi_values.append(tsi)
        stability.append(1 if tsi > 0 else 0)

    return (
        max_angle_values,
        tsi_values,
        stability
    )

# ============================================================
# APPLY 3-PHASE LINE FAULT
# ============================================================
def apply_line_fault(f, t, c):

    # 3-phase fault only.
    # PSS/E 36 syntax confirmed from the working
    # generated command:
    #
    # dist_branch_fault(from_bus, to_bus, ckt,
    #                   units, base_kv, [G, B])

    ierr = psspy.dist_branch_fault(
        f,
        t,
        c,
        1,
        345.0,
        [0.0, -0.2E+10]
    )

    if ierr != 0:
        raise RuntimeError(
            "3PH line fault failed: "
            "{} - {} ckt {} | ierr={}".format(
                f, t, c, ierr
            )
        )


# ============================================================
# SAVE CSV ROW
# ============================================================
def save(row):

    with open(
        CSV_FILE,
        "a",
        newline=""
    ) as f:

        csv.writer(f).writerow(row)


# ============================================================
# CONTINGENCY LISTS
# ============================================================

# All unique pairs of the 12 load buses:
# C(12,2) = 66 double load-bus contingencies
DOUBLE_LOAD_BUSES = list(
    combinations(LOAD_BUSES, 2)
)

# All unique pairs of the 10 generator buses:
# C(10,2) = 45 double generator contingencies
DOUBLE_GEN_BUSES = list(
    combinations([b for b in GEN_BUSES if b != REF_BUS], 2)
)



# ============================================================
# LINE-FAULT TEST MODE
# ============================================================
# Set True for the first run.
# It runs ONE line-fault scenario only.
# After it works, set False for the full dataset.
# ============================================================

RUN_LINE_TEST_ONLY = False

if RUN_LINE_TEST_ONLY:

    TEST_LOAD_LEVEL = 100
    TEST_GENERATOR_DISPATCH = 1

    TEST_FB, TEST_TB, TEST_CKT = LINE_BRANCHES[0]

    print("\n==========================================")
    print("LINE FAULT TEST MODE")
    print("==========================================")
    print("Load level:", TEST_LOAD_LEVEL, "%")
    print("Generator dispatch:", TEST_GENERATOR_DISPATCH)
    print("Test line:", TEST_FB, "-", TEST_TB, "ckt", TEST_CKT)
    print("Fault: 3PH")
    print("Fault time:", FAULT_TIME, "s")
    print("Line trip:", CLEAR_TIME, "s")
    print("Final time:", FINAL_TIME, "s")
    print("==========================================")

    TEST_LOAD_DATA, TEST_TOTAL_LOAD = (
        generate_load_scenario(
            TEST_LOAD_LEVEL
        )
    )

    print("Total load:", round(TEST_TOTAL_LOAD, 3), "MW")

    # Original SAV -> load change -> load flow -> dynamics
    converged = fresh_case(
        TEST_LOAD_DATA,
        TEST_GEN_DISPATCH
    )

    if not converged:
        raise RuntimeError(
            "TEST FAILED: load flow did not converge."
        )

    print("Load flow: CONVERGED")

    setup_channels()

    ierr = psspy.strt_2(
        [1, 1],
        OUT_FILE
    )

    if ierr != 0:
        raise RuntimeError(
            "TEST FAILED: dynamic simulation could not start."
        )

    # Pre-fault
    print("Running pre-fault to", FAULT_TIME, "s...")
    ierr = psspy.run(
        1,
        FAULT_TIME,
        0,
        1,
        1
    )

    if ierr != 0:
        raise RuntimeError(
            "TEST FAILED: pre-fault run error."
        )

    # 3PH line fault
    print(
        "Applying 3PH fault on line",
        TEST_FB,
        "-",
        TEST_TB,
        "ckt",
        TEST_CKT
    )

    apply_line_fault(
        TEST_FB,
        TEST_TB,
        TEST_CKT
    )

    # Fault until 1.30 s
    print("Running fault until", CLEAR_TIME, "s...")
    ierr = psspy.run(
        1,
        CLEAR_TIME,
        0,
        1,
        1
    )

    if ierr != 0:
        raise RuntimeError(
            "TEST FAILED: fault-period run error."
        )

    # Trip the line. DO NOT use dist_clear_fault().
    print(
        "TRIPPING LINE:",
        TEST_FB,
        "-",
        TEST_TB,
        "ckt",
        TEST_CKT
    )

    ierr = psspy.dist_branch_trip(
        TEST_FB,
        TEST_TB,
        TEST_CKT
    )

    if ierr != 0:
        raise RuntimeError(
            "TEST FAILED: line trip error, ierr={}".format(
                ierr
            )
        )

    # Post-trip
    print("Running post-trip to", FINAL_TIME, "s...")
    ierr = psspy.run(
        1,
        FINAL_TIME,
        0,
        1,
        1
    )

    if ierr != 0:
        raise RuntimeError(
            "TEST FAILED: post-trip run error."
        )

    print("\n==========================================")
    print("LINE FAULT TEST COMPLETED SUCCESSFULLY")
    print("==========================================")
    print("Faulted line:", TEST_FB, "-", TEST_TB, "ckt", TEST_CKT)
    print("Fault type: 3PH")
    print("Fault time:", FAULT_TIME, "s")
    print("Line trip time:", CLEAR_TIME, "s")
    print("Simulation final time:", FINAL_TIME, "s")
    print("OUT file:", OUT_FILE)
    print("==========================================")

    raise SystemExit


# ============================================================
# MAIN LOOP
# ============================================================

sid = 0

total_operating_conditions = (
    len(LOAD_LEVELS) * len(DISPATCH_VARIATIONS)
)

single_load_count = len(LOAD_BUSES)
double_load_count = len(DOUBLE_LOAD_BUSES)
line_count = len(LINE_BRANCHES)
single_gen_count = len([b for b in GEN_BUSES if b != REF_BUS])
double_gen_count = len(DOUBLE_GEN_BUSES)

contingencies_per_operating_condition = (
    single_load_count
    + double_load_count
    + line_count
    + single_gen_count
    + double_gen_count
)

expected_total = (
    total_operating_conditions
    * contingencies_per_operating_condition
)

print("\n==========================================")
print("OPERATING CONDITIONS")
print("==========================================")
print(
    "Total operating conditions:",
    total_operating_conditions
)
print(
    "Single load-bus trips:",
    single_load_count
)
print(
    "Double load-bus trips:",
    double_load_count
)
print(
    "Line 3PH fault + line trips:",
    line_count
)
print(
    "Single generator trips:",
    single_gen_count
)
print(
    "Double generator trips:",
    double_gen_count
)
print(
    "Contingencies per operating condition:",
    contingencies_per_operating_condition
)
print(
    "Expected transient simulations:",
    expected_total
)
print(
    "Line fault time:",
    FAULT_TIME,
    "s"
)
print(
    "Line trip / clearing time:",
    CLEAR_TIME,
    "s"
)
print("==========================================")


# ============================================================
# OPERATING CONDITION LOOP
# ============================================================

for LOAD_LEVEL in LOAD_LEVELS:

    for GENERATOR_DISPATCH in range(1, 6):

        # ----------------------------------------------------
        # Generate the fixed load scenario for this load level.
        # Only generator dispatch changes between the five cases.
        # ----------------------------------------------------

        LOAD_DATA, TOTAL_LOAD = (
            generate_load_scenario(
                LOAD_LEVEL
            )
        )

        # Generate one of the five generator-dispatch patterns.
        GEN_DISPATCH_DATA = generate_generator_dispatch(
            LOAD_LEVEL,
            GENERATOR_DISPATCH
        )

        print("\n==========================================")
        print(
            "LOAD LEVEL:",
            LOAD_LEVEL,
            "%"
        )
        print(
            "GENERATOR DISPATCH:",
            GENERATOR_DISPATCH
        )
        print(
            "TOTAL LOAD:",
            round(TOTAL_LOAD, 3),
            "MW"
        )
        print("==========================================")


        # ====================================================
        # 1. SINGLE LOAD-BUS TRIPS
        #    NO FAULT
        # ====================================================

        for b in LOAD_BUSES:

            sid += 1

            converged = fresh_case(
                LOAD_DATA,
                GEN_DISPATCH_DATA
            )

            if not converged:
                print(
                    "LOAD FLOW FAILED:",
                    LOAD_LEVEL,
                    "V",
                    GENERATOR_DISPATCH
                )
                continue

            volt = [
                get_v(x)
                for x in ALL_BUSES
            ]

            pg = [
                get_pg(x)
                for x in GEN_BUSES
            ]

            qg = [
                get_qg(x)
                for x in GEN_BUSES
            ]

            setup_channels()

            psspy.strt_2(
                [0, 0],
                OUT_FILE
            )

            psspy.run(
                0,
                FAULT_TIME,
                1,
                1,
                1
            )

            # No fault: directly disconnect the load bus.
            psspy.dist_bus_trip(
                b
            )

            psspy.run(
                0,
                FINAL_TIME,
                1,
                1,
                1
            )

            title, chanid, ch = (
                dyntools.CHNF(
                    OUT_FILE
                ).get_data()
            )

            # PSS/E stores the simulation time vector in ch["time"].
            time_data = ch["time"]

            ra = [
                ch[i][0] - ch[11][0]
                for i in range(1, 11)
            ]

            sp = [
                ch[i + 11][99]
                for i in range(1, 11)
            ]

            max_angle, tsi, stability = (
                compute_tsi(ch, time_data)
            )

            save([
                sid,
                LOAD_LEVEL,
                GENERATOR_DISPATCH,
                DISPATCH_CATEGORY[GENERATOR_DISPATCH],
                round(TOTAL_LOAD, 4),
                "LOAD_BUS_TRIP",
                "NO_FAULT",
                "BUS_TRIP",
                f"BUS_{b}",
                FAULT_TIME,
                0.0
            ] + volt + pg + qg + ra + sp + max_angle + tsi + stability)


        # ====================================================
        # 2. DOUBLE LOAD-BUS TRIPS
        #    NO FAULT
        # ====================================================

        for b1, b2 in DOUBLE_LOAD_BUSES:

            sid += 1

            converged = fresh_case(
                LOAD_DATA,
                GEN_DISPATCH_DATA
            )

            if not converged:
                print(
                    "LOAD FLOW FAILED:",
                    LOAD_LEVEL,
                    "V",
                    GENERATOR_DISPATCH
                )
                continue

            volt = [
                get_v(x)
                for x in ALL_BUSES
            ]

            pg = [
                get_pg(x)
                for x in GEN_BUSES
            ]

            qg = [
                get_qg(x)
                for x in GEN_BUSES
            ]

            setup_channels()

            psspy.strt_2(
                [0, 0],
                OUT_FILE
            )

            psspy.run(
                0,
                FAULT_TIME,
                1,
                1,
                1
            )

            # Simultaneous loss of both load buses.
            psspy.dist_bus_trip(
                b1
            )

            psspy.dist_bus_trip(
                b2
            )

            psspy.run(
                0,
                FINAL_TIME,
                1,
                1,
                1
            )

            title, chanid, ch = (
                dyntools.CHNF(
                    OUT_FILE
                ).get_data()
            )

            # PSS/E stores the simulation time vector in ch["time"].
            time_data = ch["time"]

            ra = [
                ch[i][0] - ch[11][0]
                for i in range(1, 11)
            ]

            sp = [
                ch[i + 11][99]
                for i in range(1, 11)
            ]

            max_angle, tsi, stability = (
                compute_tsi(ch, time_data)
            )

            save([
                sid,
                LOAD_LEVEL,
                GENERATOR_DISPATCH,
                DISPATCH_CATEGORY[GENERATOR_DISPATCH],
                round(TOTAL_LOAD, 4),
                "DOUBLE_LOAD_BUS_TRIP",
                "NO_FAULT",
                "BUS_TRIP",
                f"BUS_{b1}_{b2}",
                FAULT_TIME,
                0.0
            ] + volt + pg + qg + ra + sp + max_angle + tsi + stability)


        # ====================================================
        # 3. TRANSMISSION-LINE CONTINGENCIES
        #
        # ONLY place where a fault is applied.
        #
        # 3PH fault at 1.00 s
        # Line trip at 1.30 s
        # ====================================================

        for fb, tb, ckt in LINE_BRANCHES:

            sid += 1

            converged = fresh_case(
                LOAD_DATA,
                GEN_DISPATCH_DATA
            )

            if not converged:
                print(
                    "LOAD FLOW FAILED:",
                    LOAD_LEVEL,
                    "V",
                    GENERATOR_DISPATCH
                )
                continue

            volt = [
                get_v(x)
                for x in ALL_BUSES
            ]

            pg = [
                get_pg(x)
                for x in GEN_BUSES
            ]

            qg = [
                get_qg(x)
                for x in GEN_BUSES
            ]

            setup_channels()

            psspy.strt_2(
                [0, 0],
                OUT_FILE
            )

            psspy.run(
                0,
                FAULT_TIME,
                1,
                1,
                1
            )

            # Apply ONLY a 3-phase line fault.
            apply_line_fault(
                fb,
                tb,
                ckt
            )

            # Fault remains until 1.30 s.
            psspy.run(
                0,
                CLEAR_TIME,
                1,
                1,
                1
            )

            # Do NOT clear the fault.
            # Trip the faulted branch permanently.
            psspy.dist_branch_trip(
                fb,
                tb,
                ckt
            )

            psspy.run(
                0,
                FINAL_TIME,
                1,
                1,
                1
            )

            title, chanid, ch = (
                dyntools.CHNF(
                    OUT_FILE
                ).get_data()
            )

            # PSS/E stores the simulation time vector in ch["time"].
            time_data = ch["time"]

            ra = [
                ch[i][0] - ch[11][0]
                for i in range(1, 11)
            ]

            sp = [
                ch[i + 11][99]
                for i in range(1, 11)
            ]

            max_angle, tsi, stability = (
                compute_tsi(ch, time_data)
            )

            save([
                sid,
                LOAD_LEVEL,
                GENERATOR_DISPATCH,
                DISPATCH_CATEGORY[GENERATOR_DISPATCH],
                round(TOTAL_LOAD, 4),
                "LINE_TRIP",
                FAULT_TYPE_LABEL,
                "LINE_TRIP",
                f"LINE_{fb}_{tb}_{ckt}",
                CLEAR_TIME,
                CLEAR_TIME - FAULT_TIME
            ] + volt + pg + qg + ra + sp + max_angle + tsi + stability)


        # ====================================================
        # 4. SINGLE GENERATOR TRIPS
        #    NO FAULT
        # ====================================================

        for gen_bus in [b for b in GEN_BUSES if b != REF_BUS]:

            sid += 1

            converged = fresh_case(
                LOAD_DATA,
                GEN_DISPATCH_DATA
            )

            if not converged:
                print(
                    "LOAD FLOW FAILED:",
                    LOAD_LEVEL,
                    "V",
                    GENERATOR_DISPATCH
                )
                continue

            volt = [
                get_v(x)
                for x in ALL_BUSES
            ]

            pg = [
                get_pg(x)
                for x in GEN_BUSES
            ]

            qg = [
                get_qg(x)
                for x in GEN_BUSES
            ]

            setup_channels()

            psspy.strt_2(
                [0, 0],
                OUT_FILE
            )

            psspy.run(
                0,
                FAULT_TIME,
                1,
                1,
                1
            )

            # No fault: trip one generator.
            psspy.dist_machine_trip(
                gen_bus,
                r"""1"""
            )

            psspy.run(
                0,
                FINAL_TIME,
                1,
                1,
                1
            )

            title, chanid, ch = (
                dyntools.CHNF(
                    OUT_FILE
                ).get_data()
            )

            # PSS/E stores the simulation time vector in ch["time"].
            time_data = ch["time"]

            ra = [
                ch[i][0] - ch[11][0]
                for i in range(1, 11)
            ]

            sp = [
                ch[i + 11][99]
                for i in range(1, 11)
            ]

            max_angle, tsi, stability = (
                compute_tsi(ch, time_data)
            )

            save([
                sid,
                LOAD_LEVEL,
                GENERATOR_DISPATCH,
                DISPATCH_CATEGORY[GENERATOR_DISPATCH],
                round(TOTAL_LOAD, 4),
                "GEN_TRIP",
                "NO_FAULT",
                "MACHINE_TRIP",
                f"GEN_{gen_bus}",
                FAULT_TIME,
                0.0
            ] + volt + pg + qg + ra + sp + max_angle + tsi + stability)


        # ====================================================
        # 5. DOUBLE GENERATOR TRIPS
        #    NO FAULT
        # ====================================================

        for g1, g2 in DOUBLE_GEN_BUSES:

            sid += 1

            converged = fresh_case(
                LOAD_DATA,
                GEN_DISPATCH_DATA
            )

            if not converged:
                print(
                    "LOAD FLOW FAILED:",
                    LOAD_LEVEL,
                    "V",
                    GENERATOR_DISPATCH
                )
                continue

            volt = [
                get_v(x)
                for x in ALL_BUSES
            ]

            pg = [
                get_pg(x)
                for x in GEN_BUSES
            ]

            qg = [
                get_qg(x)
                for x in GEN_BUSES
            ]

            setup_channels()

            psspy.strt_2(
                [0, 0],
                OUT_FILE
            )

            psspy.run(
                0,
                FAULT_TIME,
                1,
                1,
                1
            )

            # Simultaneous loss of two generators.
            psspy.dist_machine_trip(
                g1,
                r"""1"""
            )

            psspy.dist_machine_trip(
                g2,
                r"""1"""
            )

            psspy.run(
                0,
                FINAL_TIME,
                1,
                1,
                1
            )

            title, chanid, ch = (
                dyntools.CHNF(
                    OUT_FILE
                ).get_data()
            )

            # PSS/E stores the simulation time vector in ch["time"].
            time_data = ch["time"]

            ra = [
                ch[i][0] - ch[11][0]
                for i in range(1, 11)
            ]

            sp = [
                ch[i + 11][99]
                for i in range(1, 11)
            ]

            max_angle, tsi, stability = (
                compute_tsi(ch, time_data)
            )

            save([
                sid,
                LOAD_LEVEL,
                GENERATOR_DISPATCH,
                DISPATCH_CATEGORY[GENERATOR_DISPATCH],
                round(TOTAL_LOAD, 4),
                "DOUBLE_GEN_TRIP",
                "NO_FAULT",
                "MACHINE_TRIP",
                f"GEN_{g1}_{g2}",
                FAULT_TIME,
                0.0
            ] + volt + pg + qg + ra + sp + max_angle + tsi + stability)


        if sid % 100 == 0:
            print(
                "Completed:",
                sid
            )


# ============================================================
# FINISHED
# ============================================================

print("\n==========================================")
print("DATASET GENERATION COMPLETE")
print("==========================================")

print(
    "Total simulations completed:",
    sid
)

print(
    "Expected simulations:",
    expected_total
)

print(
    "CSV:",
    CSV_FILE
)

print("==========================================")
