#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Monte Carlo option pricer for a European call, benchmarked against the
Black-Scholes formula, with a convergence study and antithetic-variate
variance reduction.

Author: Shashank Dokka
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

np.random.seed(0)

# ---- market / contract parameters ----
S0 = 100.0
K = 100.0
r = 0.05
sigma = 0.2
T = 1.0


# ---- Black-Scholes benchmark (exact) ----
def black_scholes_call(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


# ---- plain Monte Carlo pricer ----
def monte_carlo_call(S0, K, r, sigma, T, N):
    Z = np.random.standard_normal(N)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    payoff = np.maximum(ST - K, 0.0)
    price = np.exp(-r * T) * np.mean(payoff)
    std_error = np.exp(-r * T) * np.std(payoff) / np.sqrt(N)
    return price, std_error

def monte_carlo_asian_call(S0, K, r, sigma, T, N, m):
    dt = T / m
    Z = np.random.standard_normal((N, m))
    drift = (r - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt)
    log_paths = np.cumsum(drift + diffusion * Z, axis=1)
    S_paths = S0 * np.exp(log_paths)          # shape (N, m): price at each time step
    avg_price = S_paths.mean(axis=1)          # average along each path
    payoff = np.maximum(avg_price - K, 0.0)
    price = np.exp(-r * T) * np.mean(payoff)
    std_error = np.exp(-r * T) * np.std(payoff) / np.sqrt(N)
    return price, std_error


# ---- Monte Carlo with antithetic variates ----
def monte_carlo_call_antithetic(S0, K, r, sigma, T, N):
    half = N // 2
    Z = np.random.standard_normal(half)
    drift = (r - 0.5 * sigma**2) * T
    diffusion = sigma * np.sqrt(T)
    ST_plus = S0 * np.exp(drift + diffusion * Z)
    ST_minus = S0 * np.exp(drift + diffusion * (-Z))
    pair_avg = 0.5 * (np.maximum(ST_plus - K, 0.0) + np.maximum(ST_minus - K, 0.0))
    price = np.exp(-r * T) * np.mean(pair_avg)
    std_error = np.exp(-r * T) * np.std(pair_avg) / np.sqrt(half)
    return price, std_error


# ---- headline comparison ----
bs = black_scholes_call(S0, K, r, sigma, T)
print(f"Black-Scholes price: {bs:.4f}")

N = 100_000
asian_price, asian_se = monte_carlo_asian_call(S0, K, r, sigma, T, 50_000, 100)
p_plain, se_plain = monte_carlo_call(S0, K, r, sigma, T, N)
p_anti, se_anti = monte_carlo_call_antithetic(S0, K, r, sigma, T, N)
print(f"Plain MC:      {p_plain:.4f} +/- {se_plain:.4f}")
print(f"Asian call price:    {asian_price:.4f} +/- {asian_se:.4f}")
print(f"European (for ref):  {bs:.4f}")
print(f"Antithetic MC: {p_anti:.4f} +/- {se_anti:.4f}")
print(f"Std-error reduction: {se_plain / se_anti:.2f}x")


# ---- convergence study ----
Ns = np.logspace(2, 6, 30).astype(int)
prices, errors = [], []
for n in Ns:
    p, se = monte_carlo_call(S0, K, r, sigma, T, n)
    prices.append(p)
    errors.append(se)
prices, errors = np.array(prices), np.array(errors)

os.makedirs("figures", exist_ok=True)
plt.figure(figsize=(8, 5))
plt.axhline(bs, color="k", ls="--", label="Black-Scholes (exact)")
plt.plot(Ns, prices, "o-", color="C0", markersize=4, label="Monte Carlo")
plt.fill_between(Ns, prices - errors, prices + errors, alpha=0.3, label="±1 std error")
plt.xscale("log")
plt.xlabel("Number of simulations N")
plt.ylabel("Call price")
plt.title("Monte Carlo convergence to Black-Scholes")
plt.legend()
plt.tight_layout()
plt.savefig("figures/convergence.png", dpi=120)
plt.show()