"""Dataset loading and the context object a strategy sees.

A dataset is a table with one row per (date, ticker, text) observation:

    date        trading date the text was available on (YYYY-MM-DD)
    ticker      exchange ticker, e.g. "HLVR"
    company     company name, e.g. "Halvorsen Robotics"
    text        headline / news / context shown to the strategy
    fwd_return  realized forward return after `date`. Used only for scoring.
                It is never passed to a strategy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Union

import pandas as pd

REQUIRED_COLUMNS = ("date", "ticker", "company", "text", "fwd_return")

Aliases = Dict[str, List[str]]


@dataclass(frozen=True)
class Context:
    """What a strategy is allowed to see for one observation.

    In the blindfolded arm `ticker` and `company` are neutral IDs
    ("CO17", "Company 17"), `date` is None and dates in `text` are masked.
    """

    date: Optional[str]
    ticker: str
    company: str
    text: str
    masked: bool = False


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check columns and types; return a clean, sorted copy."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"dataset is missing column(s): {', '.join(missing)}. "
            f"Expected: {', '.join(REQUIRED_COLUMNS)}"
        )
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["ticker"] = out["ticker"].astype(str).str.strip()
    out["company"] = out["company"].astype(str).str.strip()
    out["text"] = out["text"].fillna("").astype(str)
    out["fwd_return"] = pd.to_numeric(out["fwd_return"], errors="coerce")
    bad = out["fwd_return"].isna().sum()
    if bad:
        out = out[out["fwd_return"].notna()]
    if out.empty:
        raise ValueError("dataset has no usable rows")
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def load_dataset(source: Union[str, Path, pd.DataFrame]) -> pd.DataFrame:
    """Load a CSV path or DataFrame and validate it."""
    if isinstance(source, pd.DataFrame):
        return validate(source)
    return validate(pd.read_csv(source))


def load_aliases(source: Union[None, str, Path, Mapping[str, List[str]]]) -> Aliases:
    """Load aliases keyed by ticker.

    Accepts a dict, a JSON file ({"HLVR": ["Halvorsen", "the Oslo robot maker"]}),
    or a CSV with columns ticker,alias (one alias per row).
    """
    if source is None:
        return {}
    if isinstance(source, Mapping):
        return {str(k): [str(a) for a in v] for k, v in source.items()}
    path = Path(source)
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text())
        return {str(k): [str(a) for a in v] for k, v in raw.items()}
    table = pd.read_csv(path)
    if not {"ticker", "alias"} <= set(table.columns):
        raise ValueError("aliases CSV needs columns: ticker, alias")
    out: Aliases = {}
    for t, a in zip(table["ticker"].astype(str), table["alias"].astype(str)):
        out.setdefault(t, []).append(a)
    return out


def contexts(df: pd.DataFrame, hide_date: bool = False, masked: bool = False) -> List[Context]:
    """Build strategy contexts from a (possibly anonymized) frame. Never includes fwd_return."""
    out = []
    for row in df[["date", "ticker", "company", "text"]].itertuples(index=False):
        date = None if hide_date else pd.Timestamp(row.date).strftime("%Y-%m-%d")
        out.append(Context(date=date, ticker=row.ticker, company=row.company, text=row.text, masked=masked))
    return out


def split_by_cutoff(df: pd.DataFrame, cutoff) -> tuple:
    """Rows strictly before the cutoff (the model could have seen them) and on/after it."""
    c = pd.Timestamp(cutoff)
    return df[df["date"] < c], df[df["date"] >= c]
