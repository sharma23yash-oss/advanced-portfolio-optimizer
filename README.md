# 📊 Advanced Indian Equity Portfolio Optimizer

## Project Overview
A quantitative Python-based financial modeling project implementing Harry Markowitz's **Modern Portfolio Theory (MPT)**. This model optimizes capital allocation across 15 major Indian blue-chip stocks spanning three core sectors (Banking, IT, and FMCG). 

The algorithm extracts historical market data, maps the covariance matrix, and identifies the exact asset weights required to maximize the portfolio's Sharpe Ratio against a domestic risk-free rate.

## 🏢 Asset Universe (15 NSE Stocks)
* **Banking:** HDFC Bank, ICICI Bank, SBI, Axis Bank, IDBI
* **Information Technology:** TCS, Infosys, HCL Technologies, Wipro, Persistent Systems
* **FMCG:** ITC, HUL, Varun Beverages, Godrej Consumer Products, United Spirits

## ⚙️ Technical Architecture & Constraints
* **Data Ingestion:** Automated daily price extraction via the `yfinance` API (5-year historical window).
* **Optimization Engine:** Utilizes `PyPortfolioOpt` to compute annualized expected returns and the sample covariance matrix.
* **Risk Management Constraint:** Implements a strict **2% minimum allocation floor** across all 15 assets to prevent concentration risk and mandate strict multi-sector diversification.
* **Visualization:** Uses `matplotlib` to plot 5,000 randomized portfolio weights, visualizing the Efficient Frontier and isolating the optimal risk-reward coordinate.

## 🚀 How to Run Locally
1. Clone this repository to your local machine.
2. Install the required dependencies:
   ```bash
   pip install yfinance PyPortfolioOpt matplotlib pandas
