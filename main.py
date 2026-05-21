import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
# Load dataset
df = pd.read_csv("house_data.csv")
# Input features and output
X = df[['area', 'bedrooms', 'bathrooms']]
y = df['price']
# Train model
model = LinearRegression()
model.fit(X, y)
# Take user input
area = float(input("Enter area: "))
bedrooms = int(input("Enter bedrooms: "))
bathrooms = int(input("Enter bathrooms: "))
# Predict price
prediction = model.predict([[area, bedrooms, bathrooms]])
print("Predicted house price:", prediction[0])
# Graph
plt.scatter(df['area'], df['price'], color='blue')
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("House Price vs Area")
plt.show()
