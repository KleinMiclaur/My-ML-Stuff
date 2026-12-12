import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("jeep_prices.csv")
X = df[["Year", "Mileage"]]
Y = df["Price"]

X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, Y_train)
pred = model.predict(X_test)

print("MAE :", mean_absolute_error(Y_test, pred))
print("R2 :", r2_score(Y_test, pred))

