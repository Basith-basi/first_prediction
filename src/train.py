import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os
#load the dataset
df = pd.read_csv("data/job_matching.csv")

print(df.head())
#separate features and target variable
X = df.drop("Match_Score", axis=1)
y = df["Match_Score"]
#encode text
le = LabelEncoder()

X["Education_Level"] = le.fit_transform(
    X["Education_Level"]
)
#split the data

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42
)
#createw a baseline

baseline_prediction = [y_train.mean()] * len(y_val)

baseline_mae = mean_absolute_error(
    y_val,
    baseline_prediction
)

print("Baseline MAE:", baseline_mae)
#train model

model = LinearRegression()

model.fit(
    X_train,
    y_train
)
#predict

predictions = model.predict(X_val)

#evaluate

mae = mean_absolute_error(
    y_val,
    predictions
)

r2 = r2_score(
    y_val,
    predictions
)

print("Model MAE:", mae)
print("R2 Score:", r2)
#compare
print("\nComparison")

if mae < baseline_mae:
    print("Model performs better than baseline")
else:
    print("Baseline performs better")
#error analysis
    results = pd.DataFrame({
    "Actual": y_val,
    "Predicted": predictions
})


import pandas as pd

results = pd.DataFrame({
    "Actual": y_val,
    "Predicted": predictions
})

results["Error"] = abs(
    results["Actual"]
    - results["Predicted"]
)
worst_errors = results.sort_values(
    by="Error",
    ascending=False
)

print("\nWorst Errors:")
print(worst_errors.head())

#save model

joblib.dump(
    model,
    "models/linear_regression.pkl"
)

print("Model Saved")

#save experiment log
os.makedirs("logs", exist_ok=True)

log = pd.DataFrame({
    "Model": ["Baseline", "Linear Regression"],
    "MAE": [baseline_mae, mae]
})

log.to_csv(
    "logs/experiment_log.csv",
    index=False
)

print("Experiment Log Saved")