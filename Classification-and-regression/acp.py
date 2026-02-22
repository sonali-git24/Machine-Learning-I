# ================================
# Import libraries
# ================================
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ================================
# ✅ LOAD DATA (TAB SEPARATED — IMPORTANT)
# ================================
df = pd.read_csv('titanic.csv', sep='\t')

# Clean column names
df.columns = df.columns.str.strip()

print("Columns:", df.columns.tolist())
print()

# ================================
# Drop irrelevant columns safely
# ================================
cols_to_drop = ['Name', 'Ticket', 'Cabin']
df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])

# ================================
# Info
# ================================
df.info()

# ================================
# Missing values heatmap
# ================================
plt.figure(figsize=(8, 5))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values Heatmap")
plt.show()

# ================================
# Handle missing values
# ================================
if 'Age' in df.columns:
    df['Age'] = df['Age'].interpolate()

df = df.dropna()

print("After cleaning shape:", df.shape)

# ================================
# Survival count
# ================================
plt.figure(figsize=(5, 4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.show()

# ================================
# Survival by gender
# ================================
plt.figure(figsize=(6, 4))
sns.countplot(x="Survived", hue="Sex", data=df, palette="winter")
plt.title("Survival by Gender")
plt.show()

# ================================
# Survival by class
# ================================
plt.figure(figsize=(6, 4))
sns.countplot(x="Survived", hue="Pclass", data=df, palette="PuBu")
plt.title("Survival by Passenger Class")
plt.show()

# ================================
# Age distribution
# ================================
plt.figure(figsize=(6, 4))
df["Age"].plot.hist(bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.show()