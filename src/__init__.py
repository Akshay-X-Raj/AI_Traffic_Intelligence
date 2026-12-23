"""AI-Powered Urban Traffic Intelligence - source package (models, training, data access)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "datasets" / "processed"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "models"
