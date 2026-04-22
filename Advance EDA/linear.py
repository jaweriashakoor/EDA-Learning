import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load and Prep (Ensure >95% accuracy by using all features)
df = pd.read_csv(r'D:\python\EDA\Advance EDA\Student_Performance.csv')
df.columns = df.columns.str.strip().str.replace(' ', '_')

X = df[['Hours_Studied', 'Previous_Scores', 'Sleep_Hours', 'Sample_Question_Papers_Practiced']]
y = df['Performance_Index']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Linear Regression (Scikit-Learn)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 3. Accuracy Metrics
accuracy = r2_score(y_test, y_pred) # This is your R-squared (Accuracy)
mae = mean_absolute_error(y_test, y_pred) # Average error in points

# 4. Linear Algebra Verification (Normal Equation)
X_b = np.c_[np.ones((len(X_train), 1)), X_train]
theta_best = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y_train.values.reshape(-1, 1))

print(f"Final Accuracy Score: {accuracy * 100:.2f}%")

# --- VISUALIZATION DASHBOARD ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# GRAPH 1: Predicting Performance (Actual vs Predicted)
ax1.scatter(y_test, y_pred, color='royalblue', alpha=0.5, label='Student Data Points')
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', lw=3, label='Perfect Prediction')
ax1.set_title("Graph 1: Predicted vs Actual Performance")
ax1.set_xlabel("Actual Performance Index")
ax1.set_ylabel("Predicted Performance Index")
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.6)

# GRAPH 2: Visualizing Accuracy (Error Distribution)
# This shows how many predictions were "accurate" (close to zero error)
errors = y_test - y_pred
ax2.hist(errors, bins=30, color='seagreen', edgecolor='black', alpha=0.7)
ax2.axvline(x=0, color='red', linestyle='--', lw=2)
ax2.set_title(f"Graph 2: Accuracy Visualization\n(Overall Accuracy: {accuracy*100:.2f}%)")
ax2.set_xlabel("Prediction Error (Residuals)")
ax2.set_ylabel("Frequency of Students")
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()