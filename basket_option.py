#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 13 17:57:33 2026

@author: shashankdokka
"""

import os 
import numpy as np 
import matplotlib.pyplot as plt

np.random.seed(0)

S0 = np.array([100.0, 95.0, 105.0])      # initial prices
sigma = np.array([0.20, 0.25, 0.18])     # each asset's volatility
weights = np.array([1/3, 1/3, 1/3])      # equal-weighted basket
r = 0.05
T = 1.0
K = 100.0

# correlation matrix (symmetric, 1s on the diagonal)
corr = np.array([
    [1.0, 0.5, 0.3],
    [0.5, 1.0, 0.4],
    [0.3, 0.4, 1.0],
]) 

def correlated_normals(corr, N):
    L = np.linalg.cholesky(corr)              # corr = L @ L.T
    Z = np.random.standard_normal((N, len(corr)))
    return Z @ L.T                            # each row: N correlated normals

# quick check that it actually produces the correlation you asked for
X = correlated_normals(corr, 100_000)
print("Target correlation:\n", corr)
print("Sample correlation:\n", np.round(np.corrcoef(X.T), 2))

def basket_call(S0, sigma, weights, corr, r, T, K, N):
    X = correlated_normals(corr, N)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * X)
    basket = ST @ weights
    payoff = np.maximum(basket - K, 0.0)
    price = np.exp(-r * T) * np.mean(payoff)
    std_error = np.exp(-r * T) * np.std(payoff) / np.sqrt(N)
    return price, std_error

price, se = basket_call(S0, sigma, weights, corr, r, T, K, 200_000)
print(f"Basket call price: {price:.4f} +/- {se:.4f}")

d = len(S0)
X = correlated_normals(corr, 100_000)
ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * X)
basket = ST @ weights

os.makedirs("figures", exist_ok=True)

# (a) scatter: asset 1 vs asset 2 terminal prices — shows the correlation
plt.figure(figsize=(6, 6))
plt.scatter(ST[:2000, 0], ST[:2000, 1], s=5, alpha=0.3)
plt.xlabel("Asset 1 terminal price")
plt.ylabel("Asset 2 terminal price")
plt.title(f"Correlated terminal prices (rho = {corr[0, 1]})")
plt.tight_layout()
plt.savefig("figures/correlation_scatter.png", dpi=120)

# (b) distribution of the basket value at expiry
plt.figure(figsize=(8, 5))
plt.hist(basket, bins=80, alpha=0.7, color="C0")
plt.axvline(K, color="k", ls="--", label=f"Strike K = {K}")
plt.xlabel("Basket value at expiry")
plt.ylabel("Frequency")
plt.title("Distribution of basket value at expiry")
plt.legend()
plt.tight_layout()
plt.savefig("figures/basket_distribution.png", dpi=120)
plt.show()