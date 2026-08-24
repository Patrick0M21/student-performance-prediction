# Student Performance Prediction

A beginner-friendly Machine Learning project that predicts a student's final exam score from study habits, attendance, sleep, assignment performance, and previous exam performance.

## Project Objective
The goal is to build a regression model that estimates a student's final exam score and identify which factors are useful for prediction.

## Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Dataset
`student_performance.csv` contains 200 sample student records. The dataset is synthetic and created for educational use.

## Steps
1. Load and inspect the dataset.
2. Perform basic exploratory data analysis.
3. Split the data into training and testing sets.
4. Train a Linear Regression model.
5. Evaluate the model using MAE, RMSE, and R².
6. Predict a final score for a sample student.
7. Visualize actual vs predicted scores.

## How to Run

```bash
pip install -r requirements.txt
python student_performance.py
```

The script prints model metrics and saves a chart as `actual_vs_predicted.png`.

## Example Prediction
The script includes an example student and demonstrates how the trained model can be used for prediction.

## Note
This is an educational project. The dataset is synthetic and predictions should not be used for real academic decisions.
