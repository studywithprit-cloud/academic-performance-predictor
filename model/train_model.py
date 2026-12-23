import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_DIR / "model" / "academic_model.pkl"
FEATURES = ["prev_score", "study_hours", "attendance", "sleep_hours", "mock_tests"]


def main():
    parser = argparse.ArgumentParser(description="Train a sample score-prediction model.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Model output path")
    args = parser.parse_args()

    data = pd.read_csv(PROJECT_DIR / "data" / "student_data.csv")
    train_x, test_x, train_y, test_y = train_test_split(
        data[FEATURES], data["final_score"], test_size=0.25, random_state=42
    )
    model = LinearRegression()
    model.fit(train_x, train_y)
    error = mean_absolute_error(test_y, model.predict(test_x))
    print(f"Held-out mean absolute error: {error:.2f} points ({len(test_y)} sample rows)")
    joblib.dump(model, args.model)
    print(f"Saved model to {args.model}")


if __name__ == "__main__":
    main()
