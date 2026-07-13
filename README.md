# Monte Carlo Methods for Option Pricing

A NumPy **Monte Carlo** toolkit pricing European, Asian, and multi-asset basket options — validated
against the Black-Scholes formula, with a convergence study, **antithetic-variate variance reduction**,
and **correlated multi-asset simulation** via Cholesky decomposition.

![Monte Carlo convergence to Black-Scholes](figures/convergence.png)

## What it does

Instead of solving the Black-Scholes PDE, this prices options by **simulating thousands of random
stock-price paths** under risk-neutral geometric Brownian motion, averaging the discounted payoff.
It covers:

- **European call** priced by Monte Carlo, benchmarked against the exact Black-Scholes price.
- **A convergence study** showing the estimate homing in on the exact price as the number of
  simulations grows (the classic 1/√N law).
- **Antithetic variates** — a variance-reduction technique that pairs each random draw `Z` with `−Z`
  to cut the estimator's variance for the same amount of computation.
- **An arithmetic Asian call**, whose payoff depends on the *average* price along each path and which
  has **no closed-form solution** — the case that shows why Monte Carlo matters.
- **A multi-asset basket call** on three *correlated* assets, using a Cholesky decomposition of the
  correlation matrix to generate correlated price shocks.

## Results

| Method | Price | Std error |
|---|---|---|
| Black-Scholes (exact) | 10.4506 | — |
| Monte Carlo (plain, N = 10⁵) | 10.4695 | 0.0465 |
| Monte Carlo (antithetic, N = 10⁵) | 10.4619 | 0.0330 |
| Asian call (path-dependent) | 5.7914 | 0.0357 |
| Basket call (3 correlated assets) | 9.1156 | 0.0271 |

- The Monte Carlo estimate agrees with Black-Scholes within simulation error, and converges tightly
  onto it at 10⁶ paths (see figure).
- **Antithetic variates cut the standard error by ~1.4×** for the same number of paths.
- The **Asian option is far cheaper** than the European (5.79 vs 10.45): averaging over the path
  smooths out extreme prices, reducing the option's value.
- The **basket option (9.12) is cheaper than a single-asset call** (10.45) — a diversification
  discount. The size of the discount depends on the correlations: lower correlation means more
  diversification and a cheaper basket; perfect correlation removes the benefit entirely.

## Multi-asset basket

`basket_option.py` prices a basket call on three correlated assets. The correlation is imposed with a
Cholesky decomposition of the correlation matrix — the sample correlation of the generated shocks is
printed as a check, and matches the target exactly. The scatter of two assets' terminal prices shows
the correlation visually (a tilted cloud), and the histogram shows the distribution of basket values
at expiry relative to the strike.

![Correlated terminal prices](figures/correlation_scatter.png)
![Distribution of basket value at expiry](figures/basket_distribution.png)

## The quant connection

This prices the *same* option as my [Black-Scholes PINN](https://github.com/shash0618/black-scholes-pinn)
by a completely different route — brute-force simulation instead of solving the PDE. The two agreeing
is a nice cross-check, and Monte Carlo extends to payoffs (like the Asian) that the PDE/formula can't
easily handle.

## Run it

```bash
pip install -r requirements.txt
python monte_carlo_pricer.py     # European pricing, convergence, antithetic, Asian
python basket_option.py          # multi-asset correlated basket + plots
```

The scripts print the price comparisons and save all figures to `figures/`.

## Tech

Python · NumPy · SciPy · Matplotlib

## Possible extensions

- **Control variates** — another variance-reduction method, often even more powerful than antithetics.
- **The Greeks** via pathwise or likelihood-ratio estimators.
- **More exotics** — barrier or lookback options.
- **Stochastic volatility** (Heston) — let volatility itself be random, closer to real markets.
