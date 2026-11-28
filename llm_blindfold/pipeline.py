"""Run every audit on one strategy and collect the results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .anonymize import Anonymizer, scan_residual
from .audits import (BlindfoldResult, CutoffResult, HygieneResult, ProbeResult, Verdict,
                     blindfold_test, cutoff_test, hygiene_checks, memory_probe, verdict)
from .data import Aliases, contexts, load_dataset
from .llm import LLM
from .metrics import Scorecard, periods_per_year, portfolio_returns, scorecard
from .strategy import LLMSentimentStrategy, Strategy


@dataclass
class AuditReport:
    model: str
    strategy: str
    cutoff: pd.Timestamp
    data: pd.DataFrame
    blind_data: pd.DataFrame
    signal_original: np.ndarray
    signal_blind: np.ndarray
    original: Scorecard
    blind: Scorecard
    blindfold: BlindfoldResult
    cutoff_result: CutoffResult
    probe: Optional[ProbeResult]
    hygiene: HygieneResult
    verdict: Verdict
    claimed_return: float
    adjusted_return: float
    llm_calls: int = 0
    cache_hits: int = 0
    parse_failures: int = 0
    settings: dict = field(default_factory=dict)

    def returns(self) -> pd.DataFrame:
        """Per-date portfolio returns for both arms."""
        return pd.DataFrame({
            "original": portfolio_returns(self.data, self.signal_original),
            "blindfolded": portfolio_returns(self.data, self.signal_blind),
        })


def sample_rows(df: pd.DataFrame, cutoff, n: Optional[int], seed: int = 0) -> pd.DataFrame:
    """Balanced sample: up to n/2 rows from each side of the cutoff. Keeps LLM bills small."""
    if not n or n >= len(df):
        return df
    c = pd.Timestamp(cutoff)
    pre, post = df[df["date"] < c], df[df["date"] >= c]
    k_post = min(len(post), n // 2)
    k_pre = min(len(pre), n - k_post)
    out = pd.concat([pre.sample(k_pre, random_state=seed), post.sample(k_post, random_state=seed)])
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def run_audit(
    data,
    strategy: Strategy,
    cutoff,
    aliases: Optional[Aliases] = None,
    probe_llm: Optional[LLM] = None,
    sample: Optional[int] = None,
    probe_size: int = 200,
    horizon_days: int = 1,
    cost_bps: float = 10.0,
    n_trials: int = 1,
    n_boot: int = 1000,
    hide_date: bool = True,
    seed: int = 0,
) -> AuditReport:
    """Score `strategy` with and without the blindfold, then run every audit.

    `probe_llm` defaults to the strategy's own model when it is an
    `LLMSentimentStrategy`. Pass None explicitly with a FunctionStrategy to
    skip the memory probe.
    """
    df = load_dataset(data)
    cutoff = pd.Timestamp(cutoff)
    full = df
    df = sample_rows(df, cutoff, sample, seed)

    anon = Anonymizer.from_frame(full, aliases, seed=seed + 7)
    blind_df = anon.frame(df)
    leaks = scan_residual(blind_df["text"], anon)

    s_orig = strategy.signals(contexts(df))
    s_blind = strategy.signals(contexts(blind_df, hide_date=hide_date, masked=True))

    ppy = periods_per_year(df["date"])
    sc_o = scorecard(df, s_orig, cost_bps, n_trials, ppy)
    sc_b = scorecard(df, s_blind, cost_bps, n_trials, ppy)
    bf = blindfold_test(df, s_orig, s_blind, cutoff, leaks, n_boot=n_boot, seed=seed)
    ct = cutoff_test(df, s_orig, cutoff, n_boot=n_boot, seed=seed + 1)

    if probe_llm is None and isinstance(strategy, LLMSentimentStrategy):
        probe_llm = strategy.llm
    pr = memory_probe(full, probe_llm, cutoff, n=probe_size, horizon_days=horizon_days, seed=seed + 2) if probe_llm else None
    hy = hygiene_checks(df, s_orig, cost_bps, n_trials)
    v = verdict(bf, ct, pr, hy)

    # Claimed vs leakage-adjusted annual return. The diff-in-diff return gap is
    # leakage per pre-cutoff period; remove it from the pre-cutoff share of the sample.
    pre_share = float((pd.Series(df["date"].unique()) < cutoff).mean())
    adjusted = sc_o.ann_return - max(0.0, bf.did_ret) * pre_share

    llm = getattr(strategy, "llm", None)
    return AuditReport(
        model=getattr(llm, "name", strategy.name), strategy=strategy.name, cutoff=cutoff, data=df, blind_data=blind_df,
        signal_original=s_orig, signal_blind=s_blind, original=sc_o, blind=sc_b, blindfold=bf,
        cutoff_result=ct, probe=pr, hygiene=hy, verdict=v,
        claimed_return=sc_o.ann_return, adjusted_return=adjusted,
        llm_calls=getattr(llm, "calls", 0), cache_hits=getattr(llm, "hits", 0),
        parse_failures=getattr(strategy, "parse_failures", 0),
        settings=dict(sample=sample, probe_size=probe_size, horizon_days=horizon_days, cost_bps=cost_bps,
                      n_trials=n_trials, n_boot=n_boot, hide_date=hide_date, seed=seed, rows=len(df)),
    )
