import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypfopt import expected_returns, risk_models, EfficientFrontier, plotting

# ── Configuration ────────────────────────────────────────────────────────────
TICKERS = [
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "AXISBANK.NS",
    "IDBI.NS",
    "TCS.NS",
    "INFY.NS",
    "HCLTECH.NS",
    "WIPRO.NS",
    "PERSISTENT.NS",
    "ITC.NS",
    "HINDUNILVR.NS",
    "VBL.NS",
    "GODREJCP.NS",
    "UNITDSPR.NS",
]
RISK_FREE_RATE = 0.07
PERIOD = "5y"

# ── 1. Download historical data ───────────────────────────────────────────────
print("Downloading 5-year historical data …")
raw = yf.download(TICKERS, period=PERIOD, auto_adjust=True, progress=False)

# Keep only Adj Close (or Close when auto_adjust=True)
if isinstance(raw.columns, pd.MultiIndex):
    prices = raw["Close"].dropna(how="all")
else:
    prices = raw.dropna(how="all")

# Drop any ticker whose entire column is NaN (failed downloads)
prices = prices.dropna(axis=1, how="all")

print(f"Data shape: {prices.shape}  ({prices.index[0].date()} → {prices.index[-1].date()})\n")

# ── 2. Expected returns & covariance matrix ───────────────────────────────────
mu = expected_returns.mean_historical_return(prices)          # annualised
S  = risk_models.sample_cov(prices)                           # annualised

print("Expected Annualised Returns:")
for ticker, ret in mu.items():
    print(f"  {ticker:<18} {ret:.2%}")
print()

# ── 3. Maximum Sharpe Ratio optimisation ──────────────────────────────────────
# weight_bounds forces every stock to hold at least 5% so all 6 appear in output
ef = EfficientFrontier(mu, S, weight_bounds=(0.02, 1.0))
ef.max_sharpe(risk_free_rate=RISK_FREE_RATE)
cleaned_weights = ef.clean_weights()

print("Optimal Portfolio Weights (Max Sharpe):")
for ticker, weight in cleaned_weights.items():
    print(f"  {ticker:<18} {weight:.4f}  ({weight:.2%})")
print()

perf = ef.portfolio_performance(verbose=False, risk_free_rate=RISK_FREE_RATE)
print("Portfolio Performance:")
print(f"  Expected Annual Return : {perf[0]:.2%}")
print(f"  Annual Volatility      : {perf[1]:.2%}")
print(f"  Sharpe Ratio           : {perf[2]:.4f}")

# ── 4. Plot Efficient Frontier ────────────────────────────────────────────────
print("\nGenerating Efficient Frontier plot …")

fig, ax = plt.subplots(figsize=(14, 8))

# Plot 5 000 random portfolios for visual context
n_samples = 5_000
rng = np.random.default_rng(42)
w_rand = rng.dirichlet(np.ones(len(TICKERS)), size=n_samples)
rets, vols = [], []
mu_arr = mu.values
S_arr  = S.values
for w in w_rand:
    rets.append(float(w @ mu_arr))
    vols.append(float(np.sqrt(w @ S_arr @ w)))
ax.scatter(vols, rets, c="lightsteelblue", s=10, alpha=0.5, label="Random portfolios")

# Plot the frontier curve (no asset dots — we draw them manually below)
ef_plot = EfficientFrontier(mu, S)
plotting.plot_efficient_frontier(ef_plot, ax=ax, show_assets=False)

# Individual assets with labels — use mu.index to guarantee order matches S diagonal
asset_vols = np.sqrt(np.diag(S.values))
asset_rets = mu.values
short_names = [t.replace(".NS", "") for t in mu.index]
ax.scatter(asset_vols, asset_rets, s=80, color="black", zorder=6, label="Assets")

# Per-stock offsets to avoid label collisions in the mid-cluster
LABEL_OFFSETS = {
    "HDFCBANK":   (-55, -14),
    "HINDUNILVR": (-70,   6),
    "ICICIBANK":  ( -8,  10),
    "AXISBANK":   (  8,   4),
    "SBIN":       (  8,   4),
    "IDBI":       (  8,   4),
    "ITC":        (-32,   6),
    "TCS":        (  8,  -14),
    "INFY":       (  8,  -14),
    "WIPRO":      (  8,  -14),
    "HCLTECH":    (  8,   4),
    "GODREJCP":   (  8,  12),
    "UNITDSPR":   (-60, -14),
    "PERSISTENT": (  8,   4),
    "VBL":        (  8,   4),
}
for name, av, ar in zip(short_names, asset_vols, asset_rets):
    dx, dy = LABEL_OFFSETS.get(name, (8, 4))
    ax.annotate(
        name,
        xy=(av, ar),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="black",
    )

# Mark the Max-Sharpe point
ef_ms = EfficientFrontier(mu, S, weight_bounds=(0.02, 1.0))
ef_ms.max_sharpe(risk_free_rate=RISK_FREE_RATE)
ret_ms, vol_ms, _ = ef_ms.portfolio_performance(risk_free_rate=RISK_FREE_RATE)
ax.scatter(vol_ms, ret_ms, marker="*", s=500, color="gold",
           edgecolors="black", zorder=7, label="Max Sharpe")

# Mark the Minimum Variance point
ef_mv = EfficientFrontier(mu, S, weight_bounds=(0.02, 1.0))
ef_mv.min_volatility()
ret_mv, vol_mv, _ = ef_mv.portfolio_performance(risk_free_rate=RISK_FREE_RATE)
ax.scatter(vol_mv, ret_mv, marker="D", s=120, color="crimson",
           edgecolors="black", zorder=7, label="Min Variance")

ax.set_title("Efficient Frontier – Indian Stocks (5-Year)", fontsize=16)
ax.set_xlabel("Annual Volatility (Risk)", fontsize=13)
ax.set_ylabel("Expected Annual Return", fontsize=13)
ax.legend(fontsize=11)
ax.grid(True, linestyle="--", alpha=0.4)

output_path = "efficient_frontier.png"
plt.tight_layout()
plt.savefig(output_path, dpi=150)
print(f"Plot saved → {output_path}")
