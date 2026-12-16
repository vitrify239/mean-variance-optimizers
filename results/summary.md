# Out-of-sample backtest

Source: Yahoo Finance adjusted closes (snapshot data/etf_prices.csv), 2005-01-03 to 2026-12-15.

Out-of-sample period: 2008-01-07 to 2026-12-15. Estimation window 756 trading days, rebalanced every 21 days, 5 bps one-way costs, risk-free 0.00%, mean estimator `sample`, covariance `ledoit_wolf`.

|              | CAGR   | Volatility   |   Sharpe |   Sortino | Max drawdown   |   Calmar |   Max DD length (days) | Turnover / yr   |
|:-------------|:-------|:-------------|---------:|----------:|:---------------|---------:|-----------------------:|:----------------|
| MVO λ=2      | 12.2%  | 17.8%        |     0.73 |      1.03 | -34.6%         |     0.35 |                    520 | 74.2%           |
| MVO λ=5      | 9.8%   | 15.0%        |     0.7  |      0.96 | -29.5%         |     0.33 |                    619 | 90.3%           |
| MVO λ=10     | 7.9%   | 11.6%        |     0.71 |      0.99 | -21.7%         |     0.36 |                    510 | 82.2%           |
| MVO λ=25     | 5.9%   | 7.3%         |     0.81 |      1.13 | -17.5%         |     0.33 |                    596 | 42.8%           |
| Min variance | 3.9%   | 5.3%         |     0.74 |      1.03 | -17.3%         |     0.22 |                    968 | 9.1%            |
| Max Sharpe   | 8.1%   | 9.1%         |     0.9  |      1.27 | -20.1%         |     0.4  |                    381 | 55.5%           |
| Equal weight | 6.9%   | 11.6%        |     0.64 |      0.9  | -32.1%         |     0.22 |                    522 | 14.4%           |
| SPY          | 10.7%  | 19.8%        |     0.61 |      0.87 | -51.5%         |     0.21 |                    739 | 0.0%            |

Positive ΔMaxDD = shallower drawdown than the benchmark.

|              |   Sharpe | Max drawdown   |   ΔSharpe vs Equal weight | ΔMaxDD vs Equal weight   |   ΔSharpe vs SPY | ΔMaxDD vs SPY   |
|:-------------|---------:|:---------------|--------------------------:|:-------------------------|-----------------:|:----------------|
| MVO λ=2      |     0.73 | -34.6%         |                      0.1  | -2.6%                    |             0.12 | +16.8%          |
| MVO λ=5      |     0.7  | -29.5%         |                      0.06 | +2.6%                    |             0.08 | +22.0%          |
| MVO λ=10     |     0.71 | -21.7%         |                      0.08 | +10.4%                   |             0.1  | +29.8%          |
| MVO λ=25     |     0.81 | -17.5%         |                      0.18 | +14.5%                   |             0.2  | +33.9%          |
| Min variance |     0.74 | -17.3%         |                      0.1  | +14.8%                   |             0.13 | +34.2%          |
| Max Sharpe   |     0.9  | -20.1%         |                      0.26 | +12.0%                   |             0.28 | +31.4%          |
| Equal weight |     0.64 | -32.1%         |                      0    | +0.0%                    |             0.02 | +19.4%          |
| SPY          |     0.61 | -51.5%         |                     -0.02 | -19.4%                   |             0    | +0.0%           |
