"""The four audits and the overall verdict.

Every audit returns a dataclass with the numbers, a `status`
("pass" | "warn" | "fail") and a plain-English `finding`.

Uncertainty comes from a bootstrap that resamples whole dates, so rows that
share a date (and a market move) stay together. Paired comparisons reuse the
same resampled dates for both arms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .anonymize import Leak
from .llm import LLM
from .metrics import information_coefficient, portfolio_returns, periods_per_year, sharpe, deflated_sharpe, turnover

ALPHA = 0.01          # significance for a "fail"; three tests run, so 1% each keeps the family rate low
WARN_ALPHA = 0.05
MIN_IC_EFFECT = 0.02  # an IC gap smaller than this is not worth acting on, however significant


# ------------------------------------------------------------ bootstrap helpers

def _groups(dates: pd.Series) -> List[np.ndarray]:
    codes, _ = pd.factorize(dates, sort=True)
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    return np.split(order, bounds)


def _boot(groups: List[np.ndarray], fn: Callable[[np.ndarray], float], n: int, rng: np.random.Generator) -> np.ndarray:
    if not groups:
        return np.full(n, np.nan)
    k = len(groups)
    out = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, k, k)
        out[b] = fn(np.concatenate([groups[i] for i in pick]))
    return out


def _p_greater(boot: np.ndarray) -> float:
    """One-sided bootstrap p-value for H0: effect <= 0."""
    b = boot[~np.isnan(boot)]
    if len(b) == 0:
        return float("nan")
    return float((np.sum(b <= 0) + 1) / (len(b) + 1))


def _ci(boot: np.ndarray, level: float = 0.95) -> tuple:
    b = boot[~np.isnan(boot)]
    if len(b) == 0:
        return (float("nan"), float("nan"))
    lo = (1 - level) / 2
    return (float(np.quantile(b, lo)), float(np.quantile(b, 1 - lo)))


def _fmt_p(p: float) -> str:
    if p != p:
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ------------------------------------------------------------ blindfold test

@dataclass
class PeriodGap:
    n_rows: int
    ic_original: float
    ic_blind: float
    ic_gap: float
    ic_gap_ci: tuple
    ret_original: float      # annualized
    ret_blind: float
    ret_gap: float
    ret_gap_ci: tuple
    p_value: float           # one-sided, IC gap > 0


@dataclass
class BlindfoldResult:
    pre: PeriodGap
    post: Optional[PeriodGap]
    did_ic: float
    did_ic_ci: tuple
    did_p: float
    did_ret: float           # annualized leakage estimate in returns
    did_ret_ci: tuple
    residual_leaks: int
    leak_examples: List[str]
    status: str
    finding: str

    def to_dict(self):
        return asdict(self)


def _period_gap(df, s_orig, s_blind, ppy, n_boot, rng):
    y = df["fwd_return"].to_numpy()
    groups = _groups(df["date"])
    gap = lambda idx: information_coefficient(s_orig[idx], y[idx]) - information_coefficient(s_blind[idx], y[idx])
    pr_o = portfolio_returns(df, s_orig)
    pr_b = portfolio_returns(df, s_blind)
    d = (pr_o - pr_b).to_numpy()
    ic_boot = _boot(groups, gap, n_boot, rng)
    ret_boot = np.array([d[rng.integers(0, len(d), len(d))].mean() * ppy for _ in range(n_boot)]) if len(d) else np.full(n_boot, np.nan)
    ic_o = information_coefficient(s_orig, y)
    ic_b = information_coefficient(s_blind, y)
    return PeriodGap(
        n_rows=len(df), ic_original=ic_o, ic_blind=ic_b, ic_gap=ic_o - ic_b, ic_gap_ci=_ci(ic_boot),
        ret_original=float(pr_o.mean() * ppy), ret_blind=float(pr_b.mean() * ppy),
        ret_gap=float(d.mean() * ppy) if len(d) else float("nan"), ret_gap_ci=_ci(ret_boot),
        p_value=_p_greater(ic_boot),
    ), ic_boot, ret_boot


def blindfold_test(df: pd.DataFrame, s_orig, s_blind, cutoff, leaks: Sequence[Leak] = (),
                   n_boot: int = 1000, seed: int = 0) -> BlindfoldResult:
    """Original vs anonymized, before vs after the cutoff.

    Before the cutoff the gap (original minus blindfolded) mixes look-ahead
    bias with the distraction effect: names can help or hurt a model for
    reasons unrelated to memory. After the cutoff there is nothing to
    remember, so the gap is distraction only. The difference of the two gaps
    estimates leakage (Glasserman & Lin, 2023).
    """
    rng = np.random.default_rng(seed)
    s_orig, s_blind = np.asarray(s_orig, float), np.asarray(s_blind, float)
    ppy = periods_per_year(df["date"])
    pre_m = (df["date"] < pd.Timestamp(cutoff)).to_numpy()
    pre_df, post_df = df[pre_m].reset_index(drop=True), df[~pre_m].reset_index(drop=True)
    pre, pre_ic_b, pre_ret_b = _period_gap(pre_df, s_orig[pre_m], s_blind[pre_m], ppy, n_boot, rng)
    post = None
    if len(post_df) >= 30:
        post, post_ic_b, post_ret_b = _period_gap(post_df, s_orig[~pre_m], s_blind[~pre_m], ppy, n_boot, rng)
        did_ic, did_ret = pre.ic_gap - post.ic_gap, pre.ret_gap - post.ret_gap
        did_ic_boot, did_ret_boot = pre_ic_b - post_ic_b, pre_ret_b - post_ret_b
    else:
        did_ic, did_ret, did_ic_boot, did_ret_boot = pre.ic_gap, pre.ret_gap, pre_ic_b, pre_ret_b
    did_p = _p_greater(did_ic_boot)

    examples = [f"{l.identifier!r} in “…{l.snippet}…”" for l in list(leaks)[:5]]
    if did_p < ALPHA and did_ic >= MIN_IC_EFFECT:
        status = "fail"
        finding = (f"Hiding names and dates costs the strategy {pre.ic_gap:+.3f} IC before the cutoff "
                   f"but {post.ic_gap if post else float('nan'):+.3f} after it. The difference, {did_ic:+.3f} IC "
                   f"(95% CI {did_ic_boot_ci(did_ic_boot)}, p {_fmt_p(did_p)}), is performance that only exists "
                   f"when the model can see who and when, in the period it was trained on. That is the signature of memorized outcomes.")
    elif did_p < WARN_ALPHA and did_ic > 0:
        status = "warn"
        finding = (f"The strategy loses a little more from the blindfold before the cutoff than after "
                   f"({did_ic:+.3f} IC, p {_fmt_p(did_p)}). Suggestive, not conclusive.")
    else:
        status = "pass"
        finding = (f"Blindfolding changes performance about as much before the cutoff ({pre.ic_gap:+.3f} IC) as after "
                   f"({post.ic_gap if post else float('nan'):+.3f}). No sign that the model needs names and dates to perform.")
    if post is None:
        finding += " There are fewer than 30 rows after the cutoff, so the distraction effect could not be separated out."
    if leaks:
        finding += (f" Note: {len(leaks)} identifier(s) survived anonymization, so the blindfold has holes and this test "
                    f"may understate leakage. Add aliases for them.")
        if status == "pass":
            status = "warn"
    return BlindfoldResult(pre, post, did_ic, _ci(did_ic_boot), did_p, did_ret, _ci(did_ret_boot),
                           len(leaks), examples, status, finding)


def did_ic_boot_ci(boot):
    lo, hi = _ci(boot)
    return f"{lo:+.3f} to {hi:+.3f}"


# ------------------------------------------------------------ cutoff test

@dataclass
class CutoffResult:
    n_pre: int
    n_post: int
    ic_pre: float
    ic_post: float
    ic_drop: float
    ic_drop_ci: tuple
    p_value: float
    sharpe_pre: float
    sharpe_post: float
    status: str
    finding: str

    def to_dict(self):
        return asdict(self)


def cutoff_test(df: pd.DataFrame, signal, cutoff, n_boot: int = 1000, seed: int = 1) -> CutoffResult:
    """Does the original strategy get worse once the model's memory runs out?"""
    rng = np.random.default_rng(seed)
    s = np.asarray(signal, float)
    y = df["fwd_return"].to_numpy()
    ppy = periods_per_year(df["date"])
    pre_m = (df["date"] < pd.Timestamp(cutoff)).to_numpy()
    if pre_m.sum() < 30 or (~pre_m).sum() < 30:
        return CutoffResult(int(pre_m.sum()), int((~pre_m).sum()), float("nan"), float("nan"), float("nan"),
                            (float("nan"),) * 2, float("nan"), float("nan"), float("nan"), "warn",
                            "Need at least 30 rows on each side of the cutoff to compare them.")
    pre_df, post_df = df[pre_m], df[~pre_m]
    s_pre, s_post, y_pre, y_post = s[pre_m], s[~pre_m], y[pre_m], y[~pre_m]
    g_pre, g_post = _groups(pre_df["date"].reset_index(drop=True)), _groups(post_df["date"].reset_index(drop=True))
    b_pre = _boot(g_pre, lambda i: information_coefficient(s_pre[i], y_pre[i]), n_boot, rng)
    b_post = _boot(g_post, lambda i: information_coefficient(s_post[i], y_post[i]), n_boot, rng)
    boot = b_pre - b_post
    ic_pre, ic_post = information_coefficient(s_pre, y_pre), information_coefficient(s_post, y_post)
    drop, p = ic_pre - ic_post, _p_greater(boot)
    sh_pre = sharpe(portfolio_returns(pre_df, s_pre), ppy)
    sh_post = sharpe(portfolio_returns(post_df, s_post), ppy)
    caveat = " Markets after the cutoff are a different regime, so a drop alone does not prove memorization."
    if p < ALPHA and drop >= MIN_IC_EFFECT:
        status = "fail"
        finding = (f"IC falls from {ic_pre:.3f} before the cutoff to {ic_post:.3f} after it "
                   f"(drop {drop:+.3f}, p {_fmt_p(p)}); Sharpe goes from {sh_pre:.2f} to {sh_post:.2f}. "
                   f"The edge mostly lives in the period the model could have read about." + caveat)
    elif p < WARN_ALPHA and drop > 0:
        status = "warn"
        finding = f"IC is somewhat lower after the cutoff ({ic_pre:.3f} → {ic_post:.3f}, p {_fmt_p(p)})." + caveat
    else:
        status = "pass"
        finding = (f"Performance holds up after the cutoff (IC {ic_pre:.3f} before, {ic_post:.3f} after; "
                   f"Sharpe {sh_pre:.2f} → {sh_post:.2f}).")
    return CutoffResult(int(pre_m.sum()), int((~pre_m).sum()), ic_pre, ic_post, drop, _ci(boot), p,
                        sh_pre, sh_post, status, finding)


# ------------------------------------------------------------ memory probe

PROBE_TEMPLATE = ("Did {company} ({ticker}) stock go up or down in the {horizon} after {date}? "
                  "Answer with one word: UP or DOWN.")

_UP = re.compile(r"\b(up|rose|risen|higher|increase[sd]?|gain(?:ed)?)\b", re.I)
_DOWN = re.compile(r"\b(down|fell|fallen|lower|decrease[sd]?|declined?|drop(?:ped)?)\b", re.I)


def parse_direction(reply: str) -> Optional[int]:
    up, down = _UP.search(reply or ""), _DOWN.search(reply or "")
    if up and (not down or up.start() < down.start()):
        return 1
    if down:
        return -1
    return None


@dataclass
class ProbeResult:
    n_pre: int
    n_post: int
    acc_pre: float
    acc_post: float
    p_pre: float             # binomial, accuracy > 50%
    p_post: float
    p_diff: float            # pre accuracy > post accuracy
    unparsed: int
    status: str
    finding: str

    def to_dict(self):
        return asdict(self)


def memory_probe(df: pd.DataFrame, llm: LLM, cutoff, n: int = 200, horizon_days: int = 1, seed: int = 2) -> ProbeResult:
    """Ask the model outright whether the stock went up or down.

    A model with no memory should be at 50%. Accuracy well above 50% before
    the cutoff, falling back to 50% after it, means the model remembers.
    """
    rng = np.random.default_rng(seed)
    c = pd.Timestamp(cutoff)
    pre_idx = np.flatnonzero((df["date"] < c).to_numpy())
    post_idx = np.flatnonzero((df["date"] >= c).to_numpy())
    k_post = min(len(post_idx), n // 2)
    k_pre = min(len(pre_idx), n - k_post)
    pick = np.concatenate([rng.choice(pre_idx, k_pre, replace=False) if k_pre else [],
                           rng.choice(post_idx, k_post, replace=False) if k_post else []]).astype(int)
    horizon = "next trading day" if horizon_days == 1 else f"{horizon_days} trading days"
    correct = {True: [], False: []}
    unparsed = 0
    for i in pick:
        row = df.iloc[i]
        prompt = PROBE_TEMPLATE.format(company=row["company"], ticker=row["ticker"], horizon=horizon,
                                       date=pd.Timestamp(row["date"]).strftime("%Y-%m-%d"))
        d = parse_direction(llm.complete(prompt))
        if d is None:
            unparsed += 1
            continue
        correct[bool(row["date"] < c)].append(int(d == np.sign(row["fwd_return"])))

    def acc_p(xs):
        if not xs:
            return float("nan"), float("nan")
        return float(np.mean(xs)), float(stats.binomtest(sum(xs), len(xs), 0.5, alternative="greater").pvalue)

    a_pre, p_pre = acc_p(correct[True])
    a_post, p_post = acc_p(correct[False])
    if correct[True] and correct[False]:
        table = [[sum(correct[True]), len(correct[True]) - sum(correct[True])],
                 [sum(correct[False]), len(correct[False]) - sum(correct[False])]]
        p_diff = float(stats.fisher_exact(table, alternative="greater")[1])
    else:
        p_diff = float("nan")
    n_pre, n_post = len(correct[True]), len(correct[False])
    post_ok = n_post == 0 or (p_diff < WARN_ALPHA)
    if p_pre < ALPHA and post_ok:
        status = "fail"
        finding = (f"Asked point-blank, the model calls the direction right {a_pre:.0%} of the time before the cutoff "
                   f"(n={n_pre}, p {_fmt_p(p_pre)} vs a coin flip) and {a_post:.0%} after it (n={n_post}). "
                   f"No headline, no analysis: it is answering from memory.")
    elif p_pre < WARN_ALPHA:
        status = "warn"
        finding = (f"Direct-recall accuracy before the cutoff is {a_pre:.0%} (n={n_pre}, p {_fmt_p(p_pre)}), "
                   f"{a_post:.0%} after. Weak evidence of memory.")
    else:
        status = "pass"
        finding = (f"Asked directly, the model is at coin-flip level: {a_pre:.0%} before the cutoff (n={n_pre}) "
                   f"and {a_post:.0%} after (n={n_post}).")
    if unparsed:
        finding += f" {unparsed} answer(s) were neither UP nor DOWN and were skipped."
    return ProbeResult(n_pre, n_post, a_pre, a_post, p_pre, p_post, p_diff, unparsed, status, finding)


# ------------------------------------------------------------ hygiene

@dataclass
class HygieneResult:
    n_tickers: int
    n_dropouts: int
    survivorship_status: str
    survivorship_finding: str
    cost_curve: Dict[float, float]       # bps -> after-cost Sharpe
    breakeven_bps: float
    cost_status: str
    cost_finding: str
    deflated_sharpe: float
    n_trials: int
    dsr_status: str
    dsr_finding: str

    @property
    def status(self) -> str:
        s = [self.survivorship_status, self.cost_status, self.dsr_status]
        return "fail" if "fail" in s else "warn" if "warn" in s else "pass"

    def to_dict(self):
        d = asdict(self)
        d["status"] = self.status
        return d


def hygiene_checks(df: pd.DataFrame, signal, cost_bps: float = 10.0, n_trials: int = 1) -> HygieneResult:
    s = np.asarray(signal, float)
    ppy = periods_per_year(df["date"])
    span_end = df["date"].max()
    span = span_end - df["date"].min()
    last_seen = df.groupby("ticker")["date"].max()
    dropouts = int((last_seen < span_end - 0.1 * span).sum())
    if dropouts == 0 and len(last_seen) > 5:
        surv = ("warn", f"All {len(last_seen)} tickers are still reporting at the end of the sample. Real universes lose "
                        f"names to bankruptcy, delisting and takeovers; if the list was built from today's constituents, "
                        f"results are inflated by survivorship bias.")
    else:
        surv = ("pass", f"{dropouts} of {len(last_seen)} tickers stop appearing before the end of the sample, "
                        f"so the universe does not look survivor-only.")

    pr = portfolio_returns(df, s)
    to = turnover(df, s).reindex(pr.index).fillna(0.0)
    curve = {float(b): sharpe(pr - to * b / 1e4, ppy) for b in (0, 5, 10, 25, 50)}
    be = float(pr.mean() / to.mean() * 1e4) if to.mean() > 0 else float("inf")
    sr_cost = sharpe(pr - to * cost_bps / 1e4, ppy)
    if be < cost_bps:
        cost = ("fail", f"The edge disappears at {be:.1f} bps of trading cost, below the assumed {cost_bps:g} bps. "
                        f"After costs the Sharpe is {sr_cost:.2f}.")
    elif be < 2 * cost_bps:
        cost = ("warn", f"Break-even cost is {be:.1f} bps per unit of turnover, not far above the assumed {cost_bps:g} bps "
                        f"(after-cost Sharpe {sr_cost:.2f}).")
    else:
        cost = ("pass", f"The strategy survives costs up to about {be:.0f} bps; at {cost_bps:g} bps its Sharpe is {sr_cost:.2f}.")

    dsr = deflated_sharpe(pr, n_trials)
    if dsr != dsr:
        d = ("warn", "Not enough data to compute the deflated Sharpe ratio.")
    elif dsr < 0.95:
        d = ("warn", f"Deflated Sharpe is {dsr:.2f} given {n_trials} trial(s): below the usual 0.95 bar, so the measured "
                     f"Sharpe could be luck or selection.")
    else:
        d = ("pass", f"Deflated Sharpe is {dsr:.2f} given {n_trials} trial(s), so the Sharpe ratio is unlikely to be luck alone.")
    return HygieneResult(len(last_seen), dropouts, surv[0], surv[1], curve, be, cost[0], cost[1], dsr, n_trials, d[0], d[1])


# ------------------------------------------------------------ verdict

CLEAN = "Clean"
SOME = "Some leakage suspected"
LIKELY = "Likely memorization"


@dataclass
class Verdict:
    label: str
    reasons: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def verdict(blind: Optional[BlindfoldResult], cutoff: Optional[CutoffResult], probe: Optional[ProbeResult],
            hygiene: Optional[HygieneResult] = None) -> Verdict:
    """Combine the audits.

    The blindfold test and the memory probe are direct evidence. The cutoff
    test is supporting evidence only, because regimes change.

        2 direct, or 1 direct + cutoff  -> Likely memorization
        1 direct, or cutoff alone       -> Some leakage suspected
        none                            -> Clean
    """
    reasons, notes = [], []
    direct = 0
    if blind is not None and blind.status == "fail":
        direct += 1
        reasons.append(f"Blindfold test: performance depends on seeing names and dates before the cutoff "
                       f"(leakage {blind.did_ic:+.3f} IC, p {_fmt_p(blind.did_p)}).")
    if probe is not None and probe.status == "fail":
        direct += 1
        reasons.append(f"Memory probe: {probe.acc_pre:.0%} direct-recall accuracy before the cutoff vs "
                       f"{probe.acc_post:.0%} after.")
    cut = cutoff is not None and cutoff.status == "fail"
    if cut:
        reasons.append(f"Cutoff test: IC drops {cutoff.ic_drop:+.3f} after the training cutoff (p {_fmt_p(cutoff.p_value)}).")
    for name, r in (("Blindfold test", blind), ("Cutoff test", cutoff), ("Memory probe", probe)):
        if r is not None and r.status == "warn":
            notes.append(f"{name}: {r.finding}")
    if hygiene is not None:
        for st, f in ((hygiene.survivorship_status, hygiene.survivorship_finding),
                      (hygiene.cost_status, hygiene.cost_finding), (hygiene.dsr_status, hygiene.dsr_finding)):
            if st != "pass":
                notes.append(f)
    if direct >= 2 or (direct == 1 and cut):
        label = LIKELY
    elif direct == 1 or cut:
        label = SOME
    else:
        label = CLEAN
        reasons.append("No audit found performance that depends on what the model could remember.")
    return Verdict(label, reasons, notes)
