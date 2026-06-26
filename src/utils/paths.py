import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS_MODELS = ROOT / "artifacts" / "models"
ARTIFACTS_METRICS = ROOT / "artifacts" / "metrics"
ARTIFACTS_PLOTS = ROOT / "artifacts" / "plots"
SQL_DIR = ROOT / "sql"
DOCS_DIR = ROOT / "docs"
NOTEBOOKS_DIR = ROOT / "notebooks"

for d in [DATA_RAW, DATA_PROCESSED, ARTIFACTS_MODELS, ARTIFACTS_METRICS, ARTIFACTS_PLOTS]:
    d.mkdir(parents=True, exist_ok=True)
