import numpy as np
import pickle
from sklearn.linear_model import LinearRegression

np.random.seed(42)


bedrooms = np.random.randint(1, 6, 100)
bathrooms = np.random.randint(1, 4, 100)
sqft_living = np.random.randint(500, 3000, 100)

price = (
    bedrooms * 50000 +
    bathrooms * 30000 +
    sqft_living * 150 +
    np.random.randint(-20000, 20000, 100)
)


X = np.random.rand(100, 16)
X[:,0] = bedrooms
X[:,1] = bathrooms
X[:,2] = sqft_living

model = LinearRegression()
model.fit(X, price)

pickle.dump(model, open("house_price_model.pkl", "wb"))

print("Model trained and saved successfully!")