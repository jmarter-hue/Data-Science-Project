#Main Question - who is the biggest pokemon

import pandas as pd
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

df = pd.read_csv (r"pokemon.csv")
pd.set_option("display.max_columns", None)
data = df.base_experience


#univariate visualization - Histogram
plt.grid(True)
plt.title("base experience for all pokemon", fontsize=18)
plt.xlabel("Names")
plt.ylabel("Base Exp")
plt.hist(data, bins=10, density=True)

#Bivariate visualization
#df.plot.line(x='name', y='types')

#measure of spread - NOTE: use only when running the univariate visualization
mean = data.mean()
median = data.median()
std = data.std()

print("Mean= " + str(mean))
print("Median= " + str(median))
print("STD= " + str(std))

xmin = mean - 3 * std
xmax = mean + 3 * std

x = np.linspace(xmin, xmax)
y = norm.pdf(x, mean, std)
plt.plot(x, y, color="orange", linewidth=2)

#linear regression - partially answers the main question of who the biggest pokemon is  
x = df.height
y = df.weight

correlation = y.corr(x)

plt.title("Height and Weight of all pokemon")
plt.xlabel("Height")
plt.ylabel("Weight")


plt.scatter(x, y)

model = np.polyfit(x, y, 1)

predict = np.poly1d(model)

print(df.height.min())
print(df.height.max())

x_lin_reg = range(43, 96)
y_lin_reg = predict(x_lin_reg)
plt.plot(x_lin_reg, y_lin_reg, color = "red")
  
plt.show()