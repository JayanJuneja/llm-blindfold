"""Scoring a set of signals against realized forward returns.

All functions take a frame with columns date, ticker, fwd_return and a signal
array aligned to it. Portfolio returns are formed per date:

    r_t = sum_i s_i * ret_i / sum_i |s_i|

a signal-weighted long-short book with gross exposure 1. Dates where every
signal is zero earn nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def information_coefficient(signal, returns) -> float:
    """Spearman rank correlation between signal and forward return. NaN if undefined."""
    s, r = np.asarray(signal, float), np.asarray(returns, float)
    if len(s) < 3 or np.ptp(s) == 0 or np.ptp(r) == 0:
        return float("nan")
    return float(stats.spearmanr(s, r)[0])


def hit_rate(signal, returns) -> float:
    """Share of non-zero signals whose sign matches the realized return."""
    s, r = np.asarray(signal, float), np.asarray(returns, float)
    m = s != 0
    if not m.any():
        return float("nan")
    return float(np.mean(np.sign(s[m]) == np.sign(r[m])))


def weights(df: pd.DataFrame, signal) -> pd.DataFrame:
    """Per-row portfolio weight s_i / sum|s| within each date."""
    w = pd.DataFrame({"date": df["date"].values, "ticker": df["ticker"].values, "s": np.asarray(signal, float)})
    gross = w.groupby("date")["s"].transform(lambda x: np.abs(x).sum())
    w["w"] = np.where(gross > 0, w["s"] / gross.replace(0, np.nan), 0.0)
    return w


def portfolio_returns(df: pd.DataFrame, signal) -> pd.Series:
    """Signal-weighted long-short return for each date in the frame."""
    w = weights(df, signal)
    w["pnl"] = w["w"].fillna(0.0).values * df["fwd_return"].values
    return w.groupby("date")["pnl"].sum().sort_index()


def turnover(df: pd.DataFrame, signal) -> pd.Series:
    """Sum of absolute weight changes per date. A name with no news has weight 0."""
    w = weights(df, signal).pivot_table(index="date", columns="ticker", values="w", aggfunc="sum").fillna(0.0).sort_index()
    return w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))


def periods_per_year(dates) -> float:
    """How many portfolio dates the sample has per calendar year."""
    d = pd.to_datetime(pd.Series(dates)).drop_duplicates().sort_values()
    if len(d) < 2:
        return 252.0
    years = (d.iloc[-1] - d.iloc[0]).days / 365.25
    return float(len(d) / years) if years > 0 else 252.0


def sharpe(returns, ppy: float) -> float:
    r = np.asarray(returns, float)
    if len(r) < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(ppy))


def deflated_sharpe(returns, n_trials: int = 1, sr_trials_var: float | None = None) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Probability that the true (per-period) Sharpe ratio is above the best
    Sharpe you would expect from `n_trials` independent tries of a strategy
    with no skill. With n_trials=1 this is the Probabilistic Sharpe Ratio
    against zero. Accounts for sample length, skew and fat tails.

    `sr_trials_var` is the variance of Sharpe ratios across the trials. If you
    don't know it, the default uses the sampling variance of a zero-skill
    Sharpe estimate, 1/(T-1).
    """
    r = np.asarray(returns, float)
    T = len(r)
    if T < 3 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    if n_trials <= 1:
        sr0 = 0.0
    else:
        v = sr_trials_var if sr_trials_var is not None else 1.0 / (T - 1)
        sr0 = np.sqrt(v) * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1.0 / n_trials)
                            + EULER_GAMMA * stats.norm.ppf(1 - 1.0 / (n_trials * np.e)))
    denom = 1 - skew * sr + (kurt - 1) / 4.0 * sr ** 2
    if denom <= 0:
        return float("nan")
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(T - 1) / np.sqrt(denom)))


@dataclass
class Scorecard:
    n_rows: int
    n_dates: int
    ic: float
    hit_rate: float
    ann_return: float
    ann_vol: float
    sharpe: float
    sharpe_after_costs: float
    avg_turnover: float
    cost_bps: float
    deflated_sharpe: float
    n_trials: int

    def to_dict(self) -> dict:
        return asdict(self)


def scorecard(df: pd.DataFrame, signal, cost_bps: float = 10.0, n_trials: int = 1, ppy: float | None = None) -> Scorecard:
    signal = np.asarray(signal, float)
    ppy = ppy or periods_per_year(df["date"])
    pr = portfolio_returns(df, signal)
    to = turnover(df, signal).reindex(pr.index).fillna(0.0)
    net = pr - to * cost_bps / 1e4
    return Scorecard(
        n_rows=len(df),
        n_dates=len(pr),
        ic=information_coefficient(signal, df["fwd_return"]),
        hit_rate=hit_rate(signal, df["fwd_return"]),
        ann_return=float(pr.mean() * ppy),
        ann_vol=float(pr.std(ddof=1) * np.sqrt(ppy)) if len(pr) > 1 else float("nan"),
        sharpe=sharpe(pr, ppy),
        sharpe_after_costs=sharpe(net, ppy),
        avg_turnover=float(to.mean()),
        cost_bps=cost_bps,
        deflated_sharpe=deflated_sharpe(pr, n_trials),
        n_trials=n_trials,
    )
