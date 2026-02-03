# -*- coding: utf-8 -*-
"""
Created on Fri Jan 30 01:14:39 2026

@author: Puja
"""

# ===============================
# TASK 3 : END TO END DATA SCIENCE PROJECT
# House Price Prediction using Flask
# ===============================

# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import joblib
from flask import Flask, request, jsonify
import threading
import requests

# -------------------------------
# Step 1: Create Dataset
# -------------------------------
data = pd.DataFrame({
    "Rooms": [1, 2, 3, 2, 4, 3, 5],
    "Area": [400, 600, 800, 700, 1200, 1000, 1500],
    "Age": [10, 15, 20, 5, 30, 10, 25],
    "Price": [200000, 250000, 300000, 270000, 500000, 400000, 600000]
})

print("Dataset:")
print(data)

# -------------------------------
# Step 2: Split Data
# -------------------------------
X = data[["Rooms", "Area", "Age"]]
y = data["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining rows:", X_train.shape[0],
      "Testing rows:", X_test.shape[0])

# -------------------------------
# Step 3: Train Model
# -------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)

print("\nPredicted Prices for Test Data:", y_pred)
print("Mean Squared Error:", mse)

# -------------------------------
# Step 4: Save Model
# -------------------------------
joblib.dump(model, "house_price_model.pkl")
print("\nModel saved successfully!")

# -------------------------------
# Step 5: Flask API
# -------------------------------
app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    rooms = data['Rooms']
    area = data['Area']
    age = data['Age']

    input_data = pd.DataFrame([[rooms, area, age]],
                              columns=["Rooms", "Area", "Age"])

    prediction = model.predict(input_data)[0]
    return jsonify({"Predicted_Price": prediction})

# Run Flask in background thread
def run_flask():
    app.run(debug=False)

thread = threading.Thread(target=run_flask)
thread.start()

# -------------------------------
# Step 6: Test API
# -------------------------------
test_input = {"Rooms": 3, "Area": 900, "Age": 10}
response = requests.post("http://127.0.0.1:5000/predict",
                          json=test_input)

print("\nTest Input:", test_input)
print("Predicted Price from API:", response.json())
