"""Settings for the PSS/E trajectory plots. Edit this file when moving to another PC."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))           # ...\TSI_Project\psse_trajectories
PROJECT_ROOT = os.path.dirname(HERE)                        # ...\TSI_Project

# ---- PSS/E installation -------------------------------------------------------------------------
PSSE_VERSION_DIR = r"C:\Program Files\PTI\PSSE36\36.5"
# Python that has psspy: PSSPY314 matches Python 3.14, PSSPY313 matches Python 3.13.
PSSE_PYTHON = ["py", "-3.14"]
PSSE_PATHS = [os.path.join(PSSE_VERSION_DIR, "PSSPY314"), os.path.join(PSSE_VERSION_DIR, "PSSBIN")]

# ---- PSS/E case files (the same ones the dataset was generated with) -------------------------------
# Default: the folder that contains TSI_Project (…\39Bus). Override with the TSI_PSSE_CASE_DIR variable.
CASE_DIR = os.environ.get("TSI_PSSE_CASE_DIR") or os.path.dirname(PROJECT_ROOT)
SAV_FILE = os.path.join(CASE_DIR, "IEEE39Bus.sav")
DYR_FILE = os.path.join(CASE_DIR, "IEEE39BusPowerSystem.dyr")

# ---- Outputs ------------------------------------------------------------------------------------------
OUTPUT_DIR = os.path.join(HERE, "output")      # one sub-folder per scenario
QUEUE_DIR = os.path.join(HERE, "queue")        # the UI drops one JSON per prediction here (see README)
QUIET_PSSE = True                              # hide PSS/E's progress text (set False to debug)

# ---- Project .venv (draws the plots; has matplotlib) and the running UI ------------------------------
VENV_PYTHON = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")
UI_URL = "http://127.0.0.1:8000"
