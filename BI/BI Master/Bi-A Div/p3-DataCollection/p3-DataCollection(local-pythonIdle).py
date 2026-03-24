# Practical 3: Data Collection from CSV (Local Python)
# Aim: Data Collection from a CSV file using pandas

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read CSV file (make sure file is in same folder OR give full path)
data = pd.read_csv("sample.csv")

print("First 5 rows:")
print(data.head())

print("\nSummary Statistics:")
print(data.describe())

print("\nInfo:")
print(data.info())

# Histogram
plt.figure(figsize=(8, 6))
sns.histplot(data[data.columns[1]], bins=20, kde=True)
plt.title("Histogram")
plt.show()

# Boxplot
plt.figure(figsize=(8, 6))
sns.boxplot(x=data.columns[0], y=data.columns[1], data=data)
plt.title("Boxplot")
plt.show()
