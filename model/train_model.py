import argparse
import numpy as np
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_DIR / "model" / "academic_model.pkl"
FEATURES = ["prev_score", "study_hours", "attendance", "sleep_hours", "mock_tests"]


def synthetic_data(rows=240):
    """Fictional classroom exercise with a known signal and independent noise."""
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({
        "prev_score": rng.integers(20, 101, rows),
        "study_hours": rng.integers(0, 31, rows),
        "attendance": rng.integers(30, 101, rows),
        "sleep_hours": rng.integers(4, 11, rows),
        "mock_tests": rng.integers(0, 11, rows),
    })
    frame["final_score"] = np.clip(
        frame.prev_score * .55 + frame.study_hours * .5 +
        frame.attendance * .2 + frame.sleep_hours + frame.mock_tests * .6 +
        rng.normal(0, 5, rows), 0, 100)
    return frame


def main():
    parser = argparse.ArgumentParser(description="Train a sample score-prediction model.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Model output path")
    parser.add_argument("--data", type=Path, help="Optional local CSV with the six documented columns")
    args = parser.parse_args()

    if args.data:
        try:
            data = pd.read_csv(args.data, usecols=FEATURES + ["final_score"]).astype(float)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if len(data) < 12 or not np.isfinite(data.to_numpy()).all():
            parser.error("Provide at least 12 complete numeric rows.")
    else:
        print("Synthetic demonstration only. No student records used.")
        data = synthetic_data()
    train_x, test_x, train_y, test_y = train_test_split(
        data[FEATURES], data["final_score"], test_size=0.25, random_state=42
    )
    model = LinearRegression()
    model.fit(train_x, train_y)
    error = mean_absolute_error(test_y, model.predict(test_x))
    print(f"Held-out mean absolute error: {error:.2f} points ({len(test_y)} sample rows)")
    baseline = mean_absolute_error(test_y, np.repeat(train_y.mean(), len(test_y)))
    print(f"Training-mean baseline MAE: {baseline:.2f} points")
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    print(f"Saved model to {args.model}")


if __name__ == "__main__":
    main()
