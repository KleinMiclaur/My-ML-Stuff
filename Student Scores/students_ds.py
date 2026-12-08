import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
df = pd.read_csv("student.csv")
X = df[["Hours"]]
Y = df["Scores"]
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, Y_train)
Y_pred = model.predict(X_test)
print("MAE:", mean_absolute_error(Y_test, Y_pred))
print("R2:", r2_score(Y_test, Y_pred))
print("m:", model.coef_)
print("c:", model.intercept_)
