"""Generate predictions and review them offline using local photographs."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "inputs" / "Bern"
RUNS = ROOT / "runs" / "bern"
PREDICTIONS = RUNS / "predictions.json"
