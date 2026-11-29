"""Command line: `llm-blindfold demo | fetch | audit | app`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .audits import CLEAN, LIKELY
from .data import load_aliases, load_dataset
from .fetch import FetchError, Fetcher, build_dataset, save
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


def cmd_fetch(args) -> int:
    tickers = [t for t in args.tickers.replace(" ", ",").split(",") if t]
    fetcher = Fetcher(cache_dir=None if args.no_cache else args.cache, delay=args.delay)
    print(f"Fetching {len(tickers)} ticker(s), {args.start} to {args.end}. "
          "Headlines: Google News RSS (personal, non-commercial use). Prices: Yahoo Finance.")
    df, aliases = build_dataset(tickers, args.start, args.end, horizon=args.horizon, lag=0 if args.same_day else 1,
                                window_days=args.window, fetcher=fetcher, progress=print)
    data, al = save(df, aliases, args.out)
    print(f"\n{len(df):,} headlines, {df.date.min()} to {df.date.max()}. Saved {data} and {al}")
    print(f"Next: llm-blindfold audit --data {data} --aliases {al} --model <spec> --cutoff YYYY-MM-DD")
    return 0


def cmd_app(args) -> int:
    from .app import serve
    serve(args.host, args.port, args.runs, open_browser=not args.no_browser)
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
    a.add_argument("--model", required=True, help="which model to test; see model specs below")
    a.add_argument("--cutoff", required=True, help="the model's training cutoff, YYYY-MM-DD")
    a.add_argument("--aliases", help="JSON {ticker: [alias, ...]} or CSV ticker,alias")
    a.add_argument("--out", default="reports", help="folder for the reports")
    a.add_argument("--name", default="report", help="file stem for the reports")
    a.add_argument("--sample", type=int, default=400, help="rows to score, balanced around the cutoff (0 = all)")
    a.add_argument("--probe-size", type=int, default=100, help="direct memory questions to ask")
    a.add_argument("--max-calls", type=int, default=None, help="hard cap on uncached model calls")
    a.add_argument("--cache", default=".blindfold_cache.sqlite", help="file that stores model replies")
    a.add_argument("--no-cache", action="store_true", help="ask the model again instead of reusing replies")
    a.add_argument("--horizon", type=int, default=1, help="days covered by fwd_return")
    a.add_argument("--cost-bps", type=float, default=10.0, help="trading cost per unit of turnover, in basis points")
    a.add_argument("--trials", type=int, default=1, help="strategy variants you tried, for the deflated Sharpe")
    a.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for p-values")
    a.add_argument("--show-date", action="store_true", help="keep the date visible in the blindfolded arm")
    a.add_argument("--seed", type=int, default=0, help="random seed, for reproducible runs")
    a.set_defaults(fn=cmd_audit)

    f = sub.add_parser("fetch", help="build a dataset from Google News headlines and Yahoo Finance prices")
    f.add_argument("--tickers", required=True, help="comma-separated, e.g. AAPL,MSFT,NVDA")
    f.add_argument("--start", required=True, help="first headline date, YYYY-MM-DD")
    f.add_argument("--end", required=True, help="last headline date, YYYY-MM-DD")
    f.add_argument("--out", default="data/news.csv", help="CSV to write; aliases go next to it")
    f.add_argument("--horizon", type=int, default=1, help="trading days covered by fwd_return")
    f.add_argument("--same-day", action="store_true",
                   help="trade on the publication day instead of the next trading day (only if your timestamps are exact)")
    f.add_argument("--window", type=int, default=30, help="days per news request; smaller finds more headlines but is slower")
    f.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    f.add_argument("--cache", default=".blindfold_fetch", help="folder for cached responses")
    f.add_argument("--no-cache", action="store_true")
    f.set_defaults(fn=cmd_fetch)

    w = sub.add_parser("app", help="open the local web app: upload a CSV or fetch tickers, then audit")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8750)
    w.add_argument("--runs", default="reports/app", help="where uploaded data and reports are kept")
    w.add_argument("--no-browser", action="store_true")
    w.set_defaults(fn=cmd_app)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except FileNotFoundError as e:
        print(f"error: file not found: {e.filename}", file=sys.stderr)
    except (ValueError, RuntimeError) as e:  # FetchError and missing API keys are RuntimeErrors
        print(f"error: {e}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\nstopped.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
