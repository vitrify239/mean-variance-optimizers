# mean-variance-optimizers

Long-only, fully-invested **mean-variance optimisation** across 4 ETFs (default
`SPY`, `EFA`, `AGG`, `GLD`). It traces the **efficient frontier** by varying risk
aversion, then runs a **walk-forward out-of-sample backtest** against an
**equal-weight** portfolio and **SPY**.

## Results

**→ Full write-up with all charts: [RESULTS.md](RESULTS.md)**

Out of sample, from 2008-01 to 2026-12, with a 3-year rolling window, monthly
rebalancing and 5 bps costs:

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
|:--|--:|--:|--:|--:|
| MVO λ=2 | 12.2% | 17.8% | 0.73 | −34.6% |
| MVO λ=10 | 7.9% | 11.6% | 0.71 | −21.7% |
| Max Sharpe | 8.1% | 9.1% | **0.90** | −20.1% |
| Min variance | 3.9% | 5.3% | 0.74 | −17.3% |
| *Equal weight* | 6.9% | 11.6% | 0.64 | −32.1% |
| *SPY* | 10.7% | 19.8% | 0.61 | −51.5% |

![Out-of-sample backtest](results/backtest.png)

## Quick start

```bash
pip install -r requirements.txt
python run.py                 # offline: uses the committed snapshot data/etf_prices.csv
python run.py --download      # fetch fresh prices from Yahoo Finance (cached in data/)
python run.py --synthetic     # simulated prices
python -m pytest -q           # 132 tests
```

`python run.py` needs no network access. It reproduces the committed `results/`
byte for byte. The snapshot holds adjusted daily closes for SPY, EFA, AGG and GLD
from 2005-01-03 to 2026-12-15. Tickers that aren't in the snapshot are downloaded
automatically.

The outputs go to `results/`:

| File | Contents |
|---|---|
| `summary.md` / `summary.csv` | CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, drawdown length, turnover, plus ΔSharpe / ΔMaxDD vs. equal weight and SPY |
| `frontier.png` / `frontier.csv` | Full-sample frontier, and the optimal weights as a function of λ |
| `backtest.png` | Growth of $1 (log scale) and drawdowns, out of sample |
| `weights_*.png` / `weights_*.csv` | The weights each strategy chose at every rebalance |
| `oos_vs_frontier.png` | The risk and return each strategy actually delivered, against the hindsight frontier |
| `oos_returns.csv` | Daily out-of-sample returns for every strategy |

### Options

```
--tickers SPY EFA AGG GLD    universe (any number; exact solver up to 12 assets)
--benchmark SPY              buy-and-hold benchmark
--start 2005-01-01 --end ... date range
--download                   fresh Yahoo Finance prices instead of the snapshot
--csv prices.csv             your own prices (date column + one column per ticker)
--synthetic                  simulated prices
--window 756                 estimation window in trading days (≈ 3 years)
--rebalance 21               holding period in trading days (≈ monthly)
--lambdas 2 5 10 25          risk-aversion values to backtest
--mean sample|bayes_stein    expected-return estimator
--cov  sample|ledoit_wolf    covariance estimator (default: ledoit_wolf)
--rf 0.0                     annual risk-free rate used in Sharpe/Sortino
--cost-bps 5                 one-way transaction cost in basis points
```

## Method

### Optimiser

For a risk-aversion coefficient $\lambda > 0$, the optimiser solves

$$
\max_{w}\; \mu^\top w - \frac{\lambda}{2}\, w^\top \Sigma w
\quad\text{s.t.}\quad \mathbf 1^\top w = 1,\;\; w \ge 0 .
$$

Here $\mathbf 1^\top w = 1$ keeps all funds invested and $w \ge 0$ rules out short selling.
For $\Sigma \succ 0$ the problem is strictly concave, so the optimum is unique. With few
assets it is solved **exactly**. On each candidate support $S$ (the set of assets held),
the KKT conditions give

$$
w_S = \frac{1}{\lambda}\,\Sigma_S^{-1}\left(\mu_S - \gamma \mathbf 1\right),
\qquad
\gamma = \frac{\mathbf 1^\top \Sigma_S^{-1}\mu_S - \lambda}{\mathbf 1^\top \Sigma_S^{-1}\mathbf 1}.
$$

The optimiser keeps the best candidate with $w_S \ge 0$, which is the global optimum.
With 4 assets there are only $2^4 - 1 = 15$ supports to check. The tests check every
solution against SciPy's SLSQP, and SLSQP is also used directly for more than 12 assets.

* **Frontier:** the optimiser sweeps $\lambda$ on a log grid. As $\lambda \to 0$ the
  portfolio goes all-in on the asset with the highest mean, and as $\lambda \to \infty$
  it converges to the long-only minimum-variance portfolio.
* **Max Sharpe (tangency):** substitute $y = w/k$ and minimise $y^\top\Sigma y$
  subject to $(\mu - r_f\mathbf 1)^\top y = 1$ and $y \ge 0$, then set
  $w = y / \mathbf 1^\top y$. It is solved exactly the same way.

### Estimators

* **Covariance:** Ledoit–Wolf (2004) shrinkage toward a scaled identity,
  $\hat\Sigma = \delta\, m I + (1-\delta) S$, which makes weights much more stable than
  the raw sample covariance. Use `--cov sample` for the raw estimate.
* **Means:** the sample mean, or Jorion (1986) Bayes–Stein shrinkage toward the
  minimum-variance portfolio's mean, using
  $\phi = \frac{N+2}{(N+2) + T(\hat\mu - \mu_0\mathbf 1)^\top \Sigma^{-1} (\hat\mu - \mu_0\mathbf 1)}$.
  Expected returns are by far the noisiest input to the optimiser.

### Walk-forward backtest

At each rebalance date $t$:

1. Each strategy estimates on returns in $[t-W+1,\, t]$ only.
2. The portfolio is rebalanced at the close of $t$, paying `cost_bps` on
   $\sum_i |w_i^{\text{target}} - w_i^{\text{drifted}}|$.
3. The weights are held for $t+1 \ldots t+h$ and **drift with prices**; there is no
   daily rebalancing. These returns are fully out of sample.
4. The window rolls forward by $h$.

All strategies, the benchmarks included, go through the same engine over the same dates.
These strategies are compared:

* `MVO λ=…` for each risk aversion in `--lambdas`
* `Min variance` and `Max Sharpe`
* `Equal weight`: $1/N$, rebalanced on the same schedule
* `SPY`: buy and hold

The initial allocation is free for every strategy, so the comparison is fair. A test
confirms there is no look-ahead: changing prices after a rebalance date leaves every
earlier weight and return unchanged.

### Metrics

* Sharpe: $\sqrt{252}\,\overline{r - r_f} / \operatorname{sd}(r - r_f)$, from daily returns
* Max drawdown: $\min_t \left(V_t / \max_{s\le t} V_s - 1\right)$, measured from an initial $V_0 = 1$
* Also reported: CAGR, Sortino, Calmar (CAGR / |MaxDD|), longest time under water, and
  one-way turnover per year

## Notes and caveats

* Mean-variance is very sensitive to $\hat\mu$, so out-of-sample results usually fall
  short of the in-sample frontier, and $1/N$ is a notoriously hard benchmark to beat
  (DeMiguel, Garlappi & Uppal, 2009). The `oos_vs_frontier.png` figure shows this gap
  directly. A strategy can sit *above* that static frontier, because time-varying
  weights can add value that no fixed mix captures.
* Sharpe ratios are computed with a constant `--rf`. For a precise excess-return
  Sharpe, supply a T-bill series instead.
* Real backtests need adjusted prices. Both the snapshot and `--download` use Yahoo's
  `auto_adjust=True` closes, adjusted for dividends and splits. GLD starts in Nov 2004,
  so the default start is 2005. The snapshot is included for research and educational
  reproducibility.
* `--synthetic` data comes from a two-regime, fat-tailed simulation. It exists to
  exercise the pipeline and says nothing about how real ETFs perform. Every figure made
  from it is labelled as such.

## Layout

```
mvo/optimizer.py   exact long-only MV, min-variance, max-Sharpe; efficient_frontier()
mvo/estimators.py  sample / Ledoit–Wolf covariance, sample / Bayes–Stein means
mvo/backtest.py    walk-forward engine + strategy factories (MVO, min-var, max-Sharpe, 1/N, single asset)
mvo/metrics.py     Sharpe, Sortino, max drawdown, CAGR, summary table
mvo/data.py        Yahoo download with CSV cache, CSV loader, synthetic generator
mvo/plotting.py    figures
run.py             command-line entry point
data/etf_prices.csv  price snapshot used by default
results/           committed outputs from `python run.py`
RESULTS.md         write-up of the results
tests/             pytest suite
```
