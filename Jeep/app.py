import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("cars_clean.csv")
df["Selling_Price_UGX"] = df["Selling_Price"] * 46.49

X = df.drop(columns=["Selling_Price", "Selling_Price_UGX"])
y = df["Selling_Price_UGX"]

model = LinearRegression()
model.fit(X, y)
print("Model ready! Let's price your Jeep.")

year = int(input("Year (e.g. 2015): "))
km = int(input("KM Driven (e.g. 80000): "))
fuel = input("Fuel - Petrol / Diesel / CNG / LPG / Electric: ").strip().title()
trans = input("Transmission - Manual / Automatic: ").strip().title()
owner = input("Owner - First / Second / Third / Fourth: ").strip().title()
seller = input("Seller - Dealer / Individual: ").strip().title()

# Build one empty row with all columns = 0
row = {col: 0 for col in X.columns}
row["Year"] = year
row["KM_Driven"] = km
row["Brand_Jeep"] = 1

if f"Fuel_{fuel}" in row:
    row[f"Fuel_{fuel}"] = 1
if f"Transmission_{trans}" in row:
    row[f"Transmission_{trans}"] = 1
if f"Seller_Type_{seller}" in row:
    row[f"Seller_Type_{seller}"] = 1

if owner == "First":
    row["Owner_First Owner"] = 1
elif owner == "Second":
    row["Owner_Second Owner"] = 1
elif owner == "Third":
    row["Owner_Third Owner"] = 1
elif owner == "Fourth":
    row["Owner_Fourth & Above Owner"] = 1

pred = model.predict(pd.DataFrame([row]))[0]
print(f"\nPredicted Jeep Price: UGX {pred:,.0f}")

# Save to log - automation twist
with open("predictions.csv", "a") as f:
    f.write(f"{year},{km},{fuel},{trans},{owner},{seller},{pred:.0f}\n")
print("Saved to predictions.csv")
