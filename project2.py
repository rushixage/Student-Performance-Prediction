import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor

df = pd.read_csv("C:/Users/sirim/OneDrive/Desktop/ml partice/student-mat.csv")

X = df[["studytime","failures","absences","G1","G2"]]
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#  KNN without scaling
model = KNeighborsRegressor()
model.fit(X_train, y_train)
pred1 = model.predict(X_test)

print("Before Scaling:")
print("MSE:", mean_squared_error(y_test, pred1))
print("R2:", r2_score(y_test, pred1))


#  KNN with scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model.fit(X_train_scaled, y_train)
pred2 = model.predict(X_test_scaled)

print("\nAfter Scaling:")
print("MSE:", mean_squared_error(y_test, pred2))
print("R2:", r2_score(y_test, pred2))


