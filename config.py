from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

RAW_CSV = DATA_DIR / "raw_tenders.csv"
CLEAN_CSV = DATA_DIR / "clean_tenders.csv"
CLEAN_LOG_CSV = DATA_DIR / "clean_log.csv"
FEATURES_CSV = DATA_DIR / "features.csv"
AUDIT_JSON = RESULTS_DIR / "audit.json"
AUDIT_CSV = RESULTS_DIR / "audit_completeness.csv"

RAW_COLUMNS = [
    "tender_id",
    "published_date",
    "award_date",
    "department",
    "category",
    "district",
    "estimated_value",
    "awarded_amount",
    "num_bids",
]

SEED = 42
RATIO_LOW = 0.5
RATIO_HIGH = 2.0
HISTORY_WINDOW_DAYS = 365

TEST_FRAC = 0.20
FIRST_TRAIN_FRAC = 0.55
N_FOLDS = 4
GAP_DAYS = 30

MIN_RECORDS_BROAD = 500
MIN_RECORDS_SINGLE_CATEGORY = 100
MIN_BIDCOUNT_COMPLETENESS = 0.80
MIN_COMPARABLES = 5
MIN_GROUP = 5
