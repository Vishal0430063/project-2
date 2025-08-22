# project-2
  #This project focuses on data preprocessing, building a predictive model using  Linear Regression, and evaluating model accuracy.
# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Create sample dataset
data = {
    'Hours_Studied': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Attendance': [60, 65, 70, 72, 75, 78, 80, 85, 90, 95],
    'Score': [40, 45, 50, 55, 60, 65, 70, 78, 85, 90]
}

df = pd.DataFrame(data)
print(df.head())

# 3. Data Visualization
sns.scatterplot(x='Hours_Studied', y='Score', data=df, label='Hours vs Score')
plt.show()

sns.scatterplot(x='Attendance', y='Score', data=df, label='Attendance vs Score')
plt.show()

# 4. Split data into features and target
X = df[['Hours_Studied', 'Attendance']]
y = df['Score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Model Evaluation
y_pred = model.predict(X_test)

print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# 7. Predict new student performance
new_data = pd.DataFrame({'Hours_Studied': [7, 9], 'Attendance': [80, 90]})
predicted_scores = model.predict(new_data)
print("Predicted Scores:\n", predicted_scores)
