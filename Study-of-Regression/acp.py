
# Making imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['figure.figsize'] = (12.0, 9.0)
# Preprocessing Input data
data = pd.read_csv('xydataset.csv')
X = data.iloc[:, 1]
Y = data.iloc[:, 2]
plt.scatter(X, Y)
plt.show()
