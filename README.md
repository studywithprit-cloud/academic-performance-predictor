# Academic Performance Predictor

A linear regression exercise with 240 synthetic examples generated from seed 42. The training script compares a linear model with a baseline that always predicts the training mean. Both use the same 60 held-out rows. Lower mean absolute error means fewer points of average absolute deviation.

## Try it

Use Python 3.11 in an isolated environment. Run these commands from this folder.

~~~sh
python -m pip install -r requirements.txt
python model/train_model.py
python predict.py
python -m unittest -v
~~~

Try 70, 10, 90, 8 and 3 at the prompts. Predictions can fall outside 0–100. The formula is invented and provides no evidence about actual student outcomes. Never use this demo for grading or admissions.

## Optional data

Use --data with a local synthetic CSV containing prev_score, study_hours (weekly), attendance (percent), sleep_hours (daily), mock_tests and final_score. Use at least 12 complete numeric rows. Keep private records out of this repository. Only load model files you trained yourself.
