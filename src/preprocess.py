import pandas as pd
data=pd.read_csv('data\Housing.csv')
# print("null values in col:",df.isnull())
# print(df.info())
# print("Duplicate rows:",df.duplicated().sum())
# print(df.dtypes)
# Binary yes/no columns
binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
for col in binary_cols:
    data[col] = data[col].map({'yes': 1, 'no': 0})

# One-hot encode furnishingstatus
data = pd.get_dummies(data, columns=['furnishingstatus'], drop_first=True)

# Save cleaned dataset
data.to_csv("data/house_prices_clean.csv", index=False)
print("Cleaned dataset saved to data/house_prices_clean.csv")
