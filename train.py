import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import joblib

df = pd.read_csv('house.csv')

df = df.drop(['longitude', 'latitude', 'population', 'households'], axis=1)

X = df.drop('median_house_value', axis=1)
Y = df['median_house_value']

X = X.fillna(X.mean(numeric_only=True))

X = pd.get_dummies(X, drop_first=True)
feature_columns = X.columns.tolist()

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(Y_test, Y_pred))
r2 = r2_score(Y_test, Y_pred)

print("RMSE (Linear Regression):", rmse)
print("R^2 (Linear Regression):", r2)
joblib.dump(model, 'house_model.pkl')
joblib.dump(scaler, 'scaler.pkl')


print("Модель и scaler сохранены")
plt.figure(figsize=(8,5))
plt.scatter(Y_test, Y_pred, alpha=0.3)
plt.plot([Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Median House Value")
plt.ylabel("Predicted Median House Value")
plt.title("Linear Regression Predictions")
plt.savefig("predictions.png", dpi=120, bbox_inches="tight")
print("График сохранён: predictions.png")



