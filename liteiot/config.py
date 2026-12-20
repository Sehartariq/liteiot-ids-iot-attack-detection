"""All settings in one place. Change them here or pass them on the command line."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Where the CICIoT2023 CSVs are: a folder of .csv files (for example the
# MERGED_CSV files Merged01.csv ... Merged05.csv), or a .zip of them.
# Default: the folder this project sits in (Downloads/IOT).
# Override with:  python main.py prepare --data "<path>"
DATA_SOURCE = ROOT.parent

DATA_DIR = ROOT / "data"            # the sample we make (never pushed to GitHub)
SAMPLE_FILE = DATA_DIR / "sample.parquet"
OUT_DIR = ROOT / "outputs"
MODEL_DIR = OUT_DIR / "models"
RESULT_DIR = OUT_DIR / "results"
FIG_DIR = OUT_DIR / "figures"
EXPORT_DIR = OUT_DIR / "router"

SEED = 42
ROWS_PER_LABEL = 10_000      # proposal: up to 10,000 rows per attack type
TEST_SIZE = 0.15
VAL_SIZE = 0.15
N_FEATURES = 20              # proposal: keep about 20 of the 46 features
LEVELS = (2, 8, 34)

# Student (tiny network)
STUDENT_HIDDEN = (32, 32)
KD_TEMPERATURE = 4.0
KD_ALPHA = 0.7               # share of the loss that comes from the teacher
CB_BETA = 0.9999              # class-balanced weight strength (Cui et al. 2019)
EPOCHS = 60
BATCH_SIZE = 512
LR = 3e-3
PATIENCE = 10

# Cross-validation
CV_FOLDS = 10


def make_dirs():
    for d in (DATA_DIR, MODEL_DIR, RESULT_DIR, FIG_DIR, EXPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
