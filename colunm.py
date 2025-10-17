import pandas as pd
data = pd.read_csv('retail_sales.csv.csv')
print("Columns:", data.columns.tolist())
print("First 2 rows:")
print(data.head(2))