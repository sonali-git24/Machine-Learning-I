import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load Titanic dataset
Titanic = pd.read_csv("titanic.csv")
print(Titanic.head())

# Check shape and null values
print(Titanic.shape)
print(Titanic.isnull().sum())

# Visualize missing values
sns.heatmap(Titanic.isnull(), cmap="spring")
plt.show()

# Drop "deck" column if it exists
Titanic.drop("deck", axis=1, inplace=True, errors='ignore')

# Drop rows with remaining null values
Titanic.dropna(inplace=True)

# Check null values again
sns.heatmap(Titanic.isnull(), cbar=False)
plt.show()
print(Titanic.isnull().sum())

# Convert categorical columns to numeric using get_dummies
# Convert categorical columns to numeric
sex = pd.get_dummies(Titanic["Sex"], drop_first=True)
embarked = pd.get_dummies(Titanic["Embarked"], drop_first=True)
pclass = pd.get_dummies(Titanic["Pclass"], drop_first=True)

# Concatenate new columns
Titanic = pd.concat([Titanic, sex, embarked, pclass], axis=1)

# View updated dataset
print(Titanic.head())

