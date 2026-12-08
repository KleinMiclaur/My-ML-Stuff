import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("Car Price.csv")
df["Selling_Price"] = df["Selling_Price"] * 46.49  # INR -> UGX

# NOW 2 FEATURES
X = df[["Year", "KM_Driven"]]
y = df["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("b0 (intercept):", model.intercept_)
print("b1 (Year):", model.coef_[0])
print("b2 (KM_Driven):", model.coef_[1])
print("MAE:", mean_absolute_error(y_test, model.predict(X_test)))
print("R2:", r2_score(y_test, model.predict(X_test)))

# Test one car: 2015, 50000 km
year = 2015
km_driven = 50000
manual = model.intercept_ + model.coef_[0] * year + model.coef_[1] * km_driven
print(f"Manual for {year}, {km_driven}km: {manual}")
print(f"Model for {year}, {km_driven}km: {model.predict(pd.DataFrame([[year, km_driven]], columns=['Year', 'KM_Driven']))}")
