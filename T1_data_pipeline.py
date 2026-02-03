# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 22:35:50 2026

@author: Puja
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Step 1: Extract (Load data)
data = pd.read_csv("data.csv")
print("Original Data:")
print(data.head())

# Step 2: Transform
# Fill missing values
data.fillna(data.mean(numeric_only=True), inplace=True)

# Scale numerical columns
scaler = StandardScaler()
num_cols = data.select_dtypes(include=['int64', 'float64']).columns
data[num_cols] = scaler.fit_transform(data[num_cols])

print("\nTransformed Data:")
print(data.head())

# Step 3: Load (Save processed data)
data.to_csv("processed_data.csv", index=False)

print("\nETL Process Completed Successfully!")


