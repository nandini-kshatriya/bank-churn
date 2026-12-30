"""Run the full project from raw data to reports."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import calibration
import data_checks
import evaluate
import explain
import explore
import fairness
import profit
import report
import train

STEPS = [
    ("Data checks", data_checks), ("Exploration", explore), ("Training", train),
    ("Evaluation", evaluate), ("Calibration", calibration), ("Profit", profit),
    ("Explanation", explain), ("Fairness", fairness),
    ("Report", report),
]

if __name__ == "__main__":
    for title, step in STEPS:
        print(f"\n=== {title} ===")
        step.main()
