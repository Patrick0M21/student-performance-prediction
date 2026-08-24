import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# 1. Load dataset
df = pd.read_csv("student_performance.csv")

print("First 5 rows:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())

# 2. Select features and target
features = [
    "study_hours_per_day",
    "attendance_percent",
    "sleep_hours",
    "assignment_score",
    "previous_exam_score"
]
X = df[features]
y = df["final_exam_score"]

# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Make predictions
predictions = model.predict(X_test)

# 6. Evaluate
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.2f}")

# 7. Example prediction
sample_student = pd.DataFrame([{
    "study_hours_per_day": 6,
    "attendance_percent": 90,
    "sleep_hours": 7,
    "assignment_score": 85,
    "previous_exam_score": 75
}])

predicted_score = model.predict(sample_student)[0]
print(f"\nExample predicted final exam score: {predicted_score:.2f}")

# 8. Visualization
plt.figure(figsize=(7, 5))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Final Exam Score")
plt.ylabel("Predicted Final Exam Score")
plt.title("Actual vs Predicted Final Exam Scores")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.show()
