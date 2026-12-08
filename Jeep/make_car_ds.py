import pandas as pd

df = pd.read_csv("Car Price.csv")

# Drop Model - too many unique values
df = df.drop(columns=["Model"])

# Turn Brand, Fuel, Seller_Type, Transmission, Owner into 0/1 columns
df = pd.get_dummies(df, columns=["Brand", "Fuel", "Seller_Type", "Transmission", "Owner"])

df.to_csv("cars_clean.csv", index=False)
print("Done, shape:", df.shape)
