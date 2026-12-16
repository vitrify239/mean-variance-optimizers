"""Static matplotlib figures for the frontier and the backtest."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import drawdown_series  # noqa: E402

# Validated categorical slots (fixed order) + neutral inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BENCH_STYLE = {"Equal weight": ("#666666", (0, (4, 2))), "SPY": ("#191919", (0, (1, 1.5)))}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)


def _pct(ax, axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    a.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=None))


def _note(fig, text):
    if text:
        fig.text(0.01, 0.005, text, fontsize=8, color=TEXT_2, ha="left", va="bottom")


def plot_frontier(frontier: pd.DataFrame, mu: pd.Series, cov: pd.DataFrame, special: dict,
                  path, title="Long-only efficient frontier", note=None):
    """Left: frontier in (vol, return) space. Right: weights vs risk aversion."""
    assets = list(mu.index)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})

    ax.plot(frontier["volatility"], frontier["exp_return"], color=SERIES[0], lw=2, zorder=2)
    vols = np.sqrt(np.diag(cov))
    ax.scatter(vols, mu, s=60, color="white", edgecolor=TEXT_2, lw=1.5, zorder=3)
    for a, v, m in zip(assets, vols, mu):
        ax.annotate(a, (v, m), xytext=(6, -3), textcoords="offset points", fontsize=9, color=TEXT)
    markers = ["D", "s", "^", "o", "v"]
    for (label, w), mk in zip(special.items(), markers):
        w = w.reindex(assets).fillna(0).to_numpy()
        r, v = float(mu @ w), float(np.sqrt(w @ cov.to_numpy() @ w))
        ax.scatter(v, r, s=70, marker=mk, color=TEXT, edgecolor="white", lw=1.5, zorder=4)
        ax.annotate(label, (v, r), xytext=(7, 4), textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xlabel("Volatility (annualised)")
    ax.set_ylabel("Expected return (annualised)")
    ax.set_xlim(left=0)
    _pct(ax, "x"); _pct(ax, "y")
    ax.set_title("Frontier traced by varying risk aversion λ", fontsize=11, loc="left")
    _style(ax)

    lam = frontier["risk_aversion"].to_numpy()
    W = frontier[assets].to_numpy().T
    ax2.stackplot(lam, W, colors=SERIES[: len(assets)], labels=assets,
                  edgecolor="white", linewidth=0.6)
    ax2.set_xscale("log")
    ax2.set_xlim(lam.min(), lam.max())
    ax2.set_ylim(0, 1)
    _pct(ax2)
    ax2.set_xlabel("Risk aversion λ (log scale)  →  more conservative")
    ax2.set_ylabel("Weight")
    ax2.set_title("Optimal weights along the frontier", fontsize=11, loc="left")
    ax2.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9,
               labelcolor=TEXT, reverse=True)
    _style(ax2)
    ax2.grid(False)

    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=TEXT)
    _note(fig, note)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _line_style(name, i):
    if name in BENCH_STYLE:
        c, ls = BENCH_STYLE[name]
        return dict(color=c, linestyle=ls, lw=1.6)
    return dict(color=SERIES[i % len(SERIES)], linestyle="-", lw=1.8)


def plot_backtest(returns: pd.DataFrame, path, title="Out-of-sample backtest", note=None):
    """Growth of $1 (log scale) on top, drawdown underneath. Same x-axis, separate y-axes."""
    wealth = (1 + returns).cumprod()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True,
                                  gridspec_kw={"height_ratios": [2.2, 1]})
    k = 0
    ends = []
    for name in returns.columns:
        st = _line_style(name, k)
        if name not in BENCH_STYLE:
            k += 1
        ax.plot(wealth.index, wealth[name], label=name, **st)
        ax2.plot(returns.index, drawdown_series(returns[name]), **st)
        ends.append((wealth[name].iloc[-1], name))
    ax.set_yscale("log")
    lo, hi = wealth.min().min(), wealth.max().max()
    nice = [v * 10**e for e in range(-2, 4) for v in (1, 1.5, 2, 3, 5, 7)]
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(
        [v for v in nice if lo * 0.95 <= v <= hi * 1.05]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"${y:,.4g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT)
    ax.set_title(title, fontsize=13, loc="left", color=TEXT)
    _style(ax)

    # direct end labels, nudged apart in log space
    ends.sort()
    gap = 0.04 * np.log(hi / lo)  # minimum label spacing, as a share of the log y-range
    placed = []
    for val, name in ends:
        y = np.log(val)
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        ax.annotate(f"{name}  ${val:,.2f}", (wealth.index[-1], np.exp(y)), xytext=(6, 0),
                    textcoords="offset points", fontsize=8, color=TEXT, va="center")

    ax2.set_ylabel("Drawdown")
    _pct(ax2)
    _style(ax2)
    _note(fig, note)
    fig.tight_layout(rect=(0, 0.03, 0.86, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_weights_over_time(weights: pd.DataFrame, path, title, note=None):
    weights = weights.loc[:, (weights > 1e-6).any()]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.stackplot(weights.index, weights.to_numpy().T, labels=weights.columns,
                 colors=SERIES[: weights.shape[1]], edgecolor="white", linewidth=0.3, step="post")
    ax.set_ylim(0, 1)
    ax.set_xlim(weights.index[0], weights.index[-1])
    _pct(ax)
    ax.set_ylabel("Weight")
    ax.set_title(title, fontsize=12, loc="left", color=TEXT)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9,
              labelcolor=TEXT, reverse=True)
    _style(ax)
    ax.grid(False)
    _note(fig, note)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ex_ante_vs_realised(frontier: pd.DataFrame, realised: pd.DataFrame, path, note=None):
    """Hindsight (full-sample) frontier vs. what each strategy actually delivered out of sample."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(frontier["volatility"], frontier["exp_return"], color=SERIES[0], lw=2,
            label="Hindsight frontier\n(static weights, out-of-sample-period moments)")
    for name, row in realised.iterrows():
        ax.scatter(row["Volatility"], row["Mean return"], s=55, color=TEXT,
                   edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(name, (row["Volatility"], row["Mean return"]), xytext=(6, 3),
                    textcoords="offset points", fontsize=8.5, color=TEXT)
    ax.set_xlabel("Realised volatility (annualised)")
    ax.set_ylabel("Realised mean return (annualised, arithmetic)")
    _pct(ax, "x"); _pct(ax, "y")
    ax.set_xlim(left=0)
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT)
    ax.set_title("Out-of-sample results vs. the hindsight frontier", fontsize=12, loc="left",
                 color=TEXT)
    _style(ax)
    _note(fig, note)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
