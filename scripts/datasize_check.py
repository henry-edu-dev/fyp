import pandas as pd

df = pd.read_csv('../dataset/tokyo.csv', parse_dates=['date'])

print("Data length:", len(df))
print("Minimum date:", df['date'].min())
print("Maximum date:", df['date'].max())
print("Rows before 2022:", (df['date'] < '2022-01-01').sum())
print("Rows in/after 2023:", (df['date'] >= '2023-01-01').sum())
