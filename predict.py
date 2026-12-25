import argparse
import math
from pathlib import Path

import joblib
import pandas as pd

from model.train_model import DEFAULT_MODEL, FEATURES


def main():
    parser = argparse.ArgumentParser(description="Run the sample score predictor.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Trained model path")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error("Train a model with python model/train_model.py first.")
    model = joblib.load(args.model)

    print("Sample Academic Score Predictor")
    prompts = [
        "Previous exam score: ",
        "Study hours per week: ",
        "Attendance percentage: ",
        "Average sleep hours: ",
        "Number of mock tests taken: ",
    ]
    try:
        values = [float(input(prompt)) for prompt in prompts]
    except (ValueError, EOFError):
        parser.error("Enter a number for each input.")
    if not all(math.isfinite(value) for value in values):
        parser.error("Each input must be finite.")

    if any(v < 0 or v > limit for v, limit in zip(values, [100, 168, 100, 24, math.inf])) or not values[-1].is_integer():
        parser.error("Use percentages from 0 to 100, valid hours and a nonnegative whole test count.")

    features = pd.DataFrame([values], columns=FEATURES)
    print(f"Demo estimate (unbounded regression): {model.predict(features)[0]:.2f}")


if __name__ == "__main__":
    main()
