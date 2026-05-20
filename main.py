import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    'area': [1000, 1500, 2000, 2500, 3000],
    'bedrooms': [2, 3, 3, 4, 4],
    'bathrooms': [1, 2, 2, 3, 3],
    'price': [200000, 300000, 400000, 500000, 600000]
}
df = pd.DataFrame(data)
X = df[['area', 'bedrooms', 'bathrooms']]
y = df['price']
model = LinearRegression()
model.fit(X, y)
area = float(input("Enter area: "))
bedrooms = int(input("Enter bedrooms: "))
bathrooms = int(input("Enter bathrooms: "))
prediction = model.predict([[area, bedrooms, bathrooms]])
print("Predicted house price:", prediction[0])
