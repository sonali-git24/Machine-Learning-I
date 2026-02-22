# ===============================
# STEP 1: Import Libraries
# ===============================
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ===============================
# STEP 2: Load Datasets
# ===============================
matches = pd.read_csv("Matches.csv")
deliveries = pd.read_csv("Deliveries.csv")

# ===============================
# STEP 3: Inspect Matches Dataset
# ===============================
print("Matches Dataset Info:")
print(matches.info())
print(matches.head())
print("Null values in Matches dataset:")
print(matches.isnull().sum())

# Visualize null values using heatmap
sns.heatmap(matches.isnull(), cmap="coolwarm", cbar=True)
plt.show()

# Drop remaining rows with null values
matches.dropna(inplace=True)
# Verify no nulls remain
print(matches.isnull().sum())
unwanted_cols_matches = ['venue', 'umpire1', 'umpire2']  # Update based on your analysis
matches.drop(columns=unwanted_cols_matches, axis=1, inplace=True, errors='ignore')

print("Matches dataset after cleaning:")
print(matches.head())

# ===============================
# STEP 6: Inspect Deliveries Dataset
# ===============================
print("Deliveries Dataset Info:")
print(deliveries.info())
print(deliveries.head())
print("Null values in Deliveries dataset:")
print(deliveries.isnull().sum())

# Visualize null values
sns.heatmap(deliveries.isnull(), cmap="coolwarm", cbar=True)
plt.show()

# ===============================
# STEP 7: Handle Null Values in Deliveries
# ===============================
# Drop rows with null values
deliveries.dropna(inplace=True)

# Verify no nulls remain
print(deliveries.isnull().sum())

# ===============================
# STEP 8: Drop Unwanted Columns in Deliveries
# ===============================
# Example columns not needed: 'player_dismissed', 'dismissal_kind', 'fielder'
unwanted_cols_deliveries = ['player_dismissed', 'dismissal_kind', 'fielder']  # Update as needed
deliveries.drop(columns=unwanted_cols_deliveries, axis=1, inplace=True, errors='ignore')

print("Deliveries dataset after cleaning:")
print(deliveries.head())

