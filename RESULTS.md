# Results: SPY, EFA, AGG, GLD

All numbers and charts below come from the committed price snapshot
[`data/etf_prices.csv`](data/etf_prices.csv). It holds Yahoo Finance dividend- and
split-adjusted daily closes from 2005-01-03 to 2026-12-15. To reproduce every file in
[`results/`](results/) exactly, offline:

```bash
python run.py
```

**Settings:** 3-year (756-day) estimation window, monthly (21-day) rebalancing, 5 bps
one-way costs, Ledoit–Wolf covariance, sample means, and $r_f = 0$. The out-of-sample
period runs from **2008-01-07 to 2026-12-15** (19 years).

## Headline

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Turnover / yr |
|:--|--:|--:|--:|--:|--:|
| MVO λ=2 | 12.2% | 17.8% | 0.73 | −34.6% | 74% |
| MVO λ=5 | 9.8% | 15.0% | 0.70 | −29.5% | 90% |
| MVO λ=10 | 7.9% | 11.6% | 0.71 | −21.7% | 82% |
| MVO λ=25 | 5.9% | 7.3% | 0.81 | −17.5% | 43% |
| Min variance | 3.9% | 5.3% | 0.74 | −17.3% | 9% |
| **Max Sharpe** | 8.1% | 9.1% | **0.90** | −20.1% | 56% |
| *Equal weight* | 6.9% | 11.6% | 0.64 | −32.1% | 14% |
| *SPY (buy & hold)* | 10.7% | 19.8% | 0.61 | −51.5% | 0% |

Turnover is one-way: half the sum of $|\Delta w|$ across all rebalances in a year. The
full table, with Sortino, Calmar, drawdown length and the differences from each
benchmark, is in [`results/summary.md`](results/summary.md).

- **Every optimised portfolio has a higher Sharpe ratio than both benchmarks.** Max
  Sharpe leads at 0.90, against 0.64 for equal weight and 0.61 for SPY.
- **Drawdowns are much smaller.** All the optimised portfolios except λ=2 cut the
  worst drawdown to between −17% and −30%. Equal weight fell −32% and SPY fell −52%.
- **Return depends on risk aversion.** $1 grew to $8.78 with MVO λ=2, $6.86 in SPY,
  $4.34 with Max Sharpe, $3.56 with equal weight and $2.06 with min variance. Only the
  most aggressive setting (λ=2) beat SPY's total return. It did so with less
  volatility, but still suffered a −35% drawdown. The more conservative settings trade
  return for much lower risk.

## Charts

### Out-of-sample growth and drawdowns

![Out-of-sample backtest](results/backtest.png)

### Efficient frontier traced by varying risk aversion λ

The left panel shows the frontier from full-sample moments. It is *in-sample*, shown for
intuition, and the backtest never uses it. The right panel shows how the optimal weights
change as $\lambda$ rises. Low $\lambda$ means all-SPY, middle values add gold, and high
$\lambda$ converges on the bond-heavy minimum-variance mix. EFA never enters: over this
sample it returned 7.8% a year against SPY's 11.6%, with higher volatility (21% against 19%)
and a 0.88 correlation with SPY.

![Efficient frontier](results/frontier.png)

### What the strategies delivered, against the hindsight frontier

The blue curve is the best *static* long-only mix you could have chosen with perfect
knowledge of the 2008–2026 means and covariances. The points show what each
walk-forward strategy actually achieved. Max Sharpe and MVO λ=2 land above the curve,
because time-varying weights can beat any fixed mix. Equal weight lands well inside it.

![Out-of-sample vs frontier](results/oos_vs_frontier.png)

### Weights chosen at each rebalance

The Max Sharpe portfolio was mostly bonds (AGG) after 2008. It moved into gold and SPY
as bonds sold off in 2022, and was 100% SPY from August to November 2023.

![Max Sharpe weights](results/weights_Max_Sharpe.png)
![MVO λ=10 weights](results/weights_MVO_lambda_10.png)
![Min variance weights](results/weights_Min_variance.png)

## Stress years

Calendar-year returns:

| | MVO λ=10 | Max Sharpe | Min variance | Equal weight | SPY |
|:--|--:|--:|--:|--:|--:|
| 2008 | −3.5% | +1.8% | +1.1% | −17.7% | −34.6% |
| 2020 | +8.7% | +12.2% | +8.5% | +15.5% | +18.3% |
| 2022 | −12.7% | −12.2% | −12.4% | −11.2% | −18.2% |

Much of the drawdown advantage comes from 2008. Going into the crisis, the trailing
3-year estimates favoured bonds and gold. In 2022 stocks and bonds fell together, and
no long-only mix of these four ETFs offered much protection.

## Robustness

Sharpe ratios under other settings. Each row reruns the full backtest. The window length
changes when the out-of-sample period starts, so the benchmarks are recomputed on each
row's own dates.

| Variant | OOS start | Max Sharpe | MVO λ=10 | Equal weight | SPY | Optimised strategies beating 1/N |
|:--|:--|--:|--:|--:|--:|:--:|
| Baseline | 2008-01 | 0.90 | 0.71 | 0.64 | 0.61 | 6 / 6 |
| Sample covariance (`--cov sample`) | 2008-01 | 0.90 | 0.71 | 0.64 | 0.61 | 6 / 6 |
| Bayes–Stein means (`--mean bayes_stein`) | 2008-01 | 0.91 | 0.73 | 0.64 | 0.61 | 5 / 6 |
| Quarterly rebalance (`--rebalance 63`) | 2008-01 | 0.87 | 0.71 | 0.63 | 0.61 | 6 / 6 |
| 25 bps costs (`--cost-bps 25`) | 2008-01 | 0.87 | 0.69 | 0.63 | 0.61 | 6 / 6 |
| $r_f$ = 2% (`--rf 0.02`) | 2008-01 | 0.62 | 0.54 | 0.47 | 0.51 | 5 / 6 |
| 2-year window (`--window 504`) | 2007-01 | 0.71 | 0.70 | 0.66 | 0.60 | 4 / 6 |
| 5-year window (`--window 1260`) | 2010-01 | 0.82 | 0.81 | 0.77 | 0.81 | 4 / 6 |

**Takeaways**

- Costs, rebalance frequency and the choice of estimator barely change the picture.
- The edge depends on the sample period. With a 5-year window, the out-of-sample period
  starts in 2010 and misses 2008, and the optimised portfolios then only roughly match
  SPY and equal weight on Sharpe. They still keep a clear drawdown advantage over SPY.
- With a 2-year window the estimates are noisier, and Max Sharpe's lead shrinks to
  about 0.05.

## Caveats

- This is a single historical path with 4 assets, so differences in Sharpe ratio of
  about 0.1–0.2 are within sampling error. Over 19 years, the standard error of an
  annualised Sharpe ratio is roughly $\sqrt{(1 + \tfrac12 \mathrm{SR}^2)/19} \approx 0.25$.
- The 4-ETF universe was picked with hindsight. Gold and US bonds both did well over
  this period.
- Sharpe ratios use a constant risk-free rate. The baseline uses $r_f = 0$, which
  flatters every strategy, low-volatility ones the most.
- Price data is from Yahoo Finance, for research and educational use. Run
  `python run.py --download` to fetch fresh prices.
