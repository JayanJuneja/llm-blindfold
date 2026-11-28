"""Command line: `llm-blindfold demo` and `llm-blindfold audit`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .audits import CLEAN, LIKELY
from .data import load_aliases, load_dataset
from .llm import BudgetExceeded, CachedLLM, MockHonestLLM, MockMemorizerLLM, from_spec
from .pipeline import run_audit
from .report import pct, write_report
from .strategy import LLMSentimentStrategy
from .synthetic import make_dataset

DEMO_CUTOFF = "2023-01-01"


def _line(name: str, rep) -> str:
    return (f"  {name:<22} {rep.verdict.label:<24} claimed {pct(rep.claimed_return):>8}  "
            f"→ leakage-adjusted {pct(rep.adjusted_return):>8}")


def cmd_demo(args) -> int:
    out = Path(args.out)
    df, aliases = make_dataset(seed=args.seed)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "synthetic_news.csv", index=False)
    print(f"Synthetic market: {len(df):,} headlines, {df.ticker.nunique()} fictional companies, "
          f"model 'training cutoff' {DEMO_CUTOFF}\n")
    results = {}
    for stem, llm in (("honest", MockHonestLLM()), ("memorizer", MockMemorizerLLM(df, DEMO_CUTOFF))):
        rep = run_audit(df, LLMSentimentStrategy(llm), DEMO_CUTOFF, aliases, n_boot=args.boot, seed=args.seed)
        paths = write_report(rep, out, stem)
        results[stem] = rep
        print(_line(f"{stem} control", rep))
        print(f"  {'':<22} {paths['html']}")
    ok = results["honest"].verdict.label == CLEAN and results["memorizer"].verdict.label == LIKELY
    print("\nDetector check:", "passed. Honest control is clean and the memorizer is caught." if ok
          else "FAILED. The controls did not separate; please open an issue.")
    return 0 if ok else 1


def cmd_audit(args) -> int:
    df = load_dataset(args.data)
    aliases = load_aliases(args.aliases)
    inner = from_spec(args.model, df=df, cutoff=args.cutoff)
    cache = None if args.no_cache else args.cache
    llm = CachedLLM(inner, cache_path=cache, max_calls=args.max_calls)
    rows = min(args.sample or len(df), len(df))
    est = 2 * rows + args.probe_size
    print(f"Auditing {inner.name} on {rows:,} rows (cutoff {args.cutoff}). "
          f"Up to {est:,} model calls before caching.")
    try:
        rep = run_audit(df, LLMSentimentStrategy(llm), args.cutoff, aliases, sample=args.sample,
                        probe_size=args.probe_size, horizon_days=args.horizon, cost_bps=args.cost_bps,
                        n_trials=args.trials, n_boot=args.boot, hide_date=not args.show_date, seed=args.seed)
    except BudgetExceeded as e:
        print(f"\nStopped: {e}", file=sys.stderr)
        return 2
    paths = write_report(rep, args.out, args.name)
    print("\n" + _line("verdict", rep))
    for r in rep.verdict.reasons:
        print(f"   - {r}")
    print(f"\n{llm.calls} new calls, {llm.hits} cached. Reports: {paths['html']}  {paths['md']}")
    if rep.parse_failures:
        print(f"Note: {rep.parse_failures} replies had no number and scored 0.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-blindfold",
                                description="Audit LLM trading backtests for look-ahead bias. Research only; never trades.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run both mock controls on a synthetic market and write reports")
    d.add_argument("--out", default="reports/demo")
    d.add_argument("--boot", type=int, default=1000, help="bootstrap resamples")
    d.add_argument("--seed", type=int, default=11)
    d.set_defaults(fn=cmd_demo)

    a = sub.add_parser("audit", help="audit a model on your own dataset",
                       formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog="model specs:\n  anthropic:<model>                     needs ANTHROPIC_API_KEY\n"
                              "  openai-compat:<base_url>:<model>      e.g. openai-compat:http://localhost:11434/v1:llama3.1\n"
                              "  mock:honest | mock:memorizer          controls")
    a.add_argument("--data", required=True, help="CSV with date,ticker,company,text,fwd_return")
    a.add_argument("--model", required=True)
    a.add_argument("--cutoff", required=True, help="the model's training cutoff, YYYY-MM-DD")
    a.add_argument("--aliases", help="JSON {ticker: [alias, ...]} or CSV ticker,alias")
    a.add_argument("--out", default="reports")
    a.add_argument("--name", default="report", help="file stem for the reports")
    a.add_argument("--sample", type=int, default=400, help="rows to score, balanced around the cutoff (0 = all)")
    a.add_argument("--probe-size", type=int, default=100, help="direct memory questions to ask")
    a.add_argument("--max-calls", type=int, default=None, help="hard cap on uncached model calls")
    a.add_argument("--cache", default=".blindfold_cache.sqlite")
    a.add_argument("--no-cache", action="store_true")
    a.add_argument("--horizon", type=int, default=1, help="days covered by fwd_return")
    a.add_argument("--cost-bps", type=float, default=10.0)
    a.add_argument("--trials", type=int, default=1, help="strategy variants you tried, for the deflated Sharpe")
    a.add_argument("--boot", type=int, default=1000)
    a.add_argument("--show-date", action="store_true", help="keep the date visible in the blindfolded arm")
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(fn=cmd_audit)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
