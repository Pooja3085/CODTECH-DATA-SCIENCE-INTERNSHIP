# -*- coding: utf-8 -*-
"""
Created on Fri Jan 30 01:27:16 2026

@author: Puja
"""

# =====================================
# TASK 4 : OPTIMIZATION MODEL
# Linear Programming using PuLP
# =====================================

import pulp

# -------------------------------
# Step 1: Define Problem
# -------------------------------
# Maximize Profit
model = pulp.LpProblem("Profit_Maximization", pulp.LpMaximize)

# -------------------------------
# Step 2: Decision Variables
# -------------------------------
# x = units of Product A
# y = units of Product B
x = pulp.LpVariable('Product_A', lowBound=0)
y = pulp.LpVariable('Product_B', lowBound=0)

# -------------------------------
# Step 3: Objective Function
# -------------------------------
model += 40 * x + 30 * y, "Total Profit"

# -------------------------------
# Step 4: Constraints
# -------------------------------
# Labor hours constraint
model += 2 * x + 1 * y <= 40, "Labor_Constraint"

# -------------------------------
# Step 5: Solve Model
# -------------------------------
model.solve()

# -------------------------------
# Step 6: Display Results
# -------------------------------
print("Status:", pulp.LpStatus[model.status])
print("Optimal Production Plan:")
print("Product A units =", x.varValue)
print("Product B units =", y.varValue)
print("Maximum Profit = ₹", pulp.value(model.objective))
