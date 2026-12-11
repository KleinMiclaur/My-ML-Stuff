import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression as lr
from sklearn.metrics import mean_absolute_error, r2_score
df = pd.read_csv("salary.csv")
df.columns = df.columns.str.strip()
x = df[["YearsExperience"]]
y = df["Salary"]
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)
model = lr()
model.fit(x_train, y_train)
pred = model.predict(x_test)
print("MAE:", mean_absolute_error(y_test, pred))
print("R2:", r2_score(y_test, pred))
print("m:", model.coef_)
print("c:", model.intercept_)
m = model.coef_
c = model.intercept_

prompt = float(input("enter year's experience_ "))
pre = m[0] * prompt + c
print(f"Predicted salary is UGX {int(pre)}")
with open("predictions.txt", "a") as f:
	f.write(f"YearsExperience: {prompt}, Predicted salary: {pre}\n")
print("Saved to predictions.txt")

