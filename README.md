# Academic Score Regression

Fit a linear regression model to a small education dataset and inspect how five numerical inputs contribute to a sample score estimate.

**Python · pandas · scikit-learn**

## How it works

The training script loads a CSV, holds out a quarter of the rows and fits a model. `predict.py` imports the same feature order to keep training and prediction aligned.

## Run locally

Provide an authorized synthetic dataset at `data/student_data.csv` with columns `prev_score`, `study_hours`, `attendance`, `sleep_hours`, `mock_tests` and `final_score`. Use a virtual environment.

```powershell
python -m pip install -r requirements.txt
python model/train_model.py
python predict.py
```

## What to check

Train once, rerun prediction and verify that the same model file is used. Both commands accept `--model` for an alternate path.

## Scope and limitations

No student records are included. The exercise does not establish predictive accuracy for real students.
