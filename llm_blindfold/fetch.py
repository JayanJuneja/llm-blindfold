"""Build a dataset from the web: headlines from Google News, prices from Yahoo Finance.

    rows, aliases = build_dataset(["AAPL", "MSFT"], "2022-01-01", "2024-06-30")

Both sources are free and keyless, and both are unofficial. Google's feed is
licensed for personal, non-commercial use and Yahoo's chart endpoint can
change without notice. Use them for your own research, keep the cache, and
switch to a licensed news feed for anything else.

Timing. Google News gives a publication *day*, not a time, so a story may have
come out after that day's close. To keep the data itself free of look-ahead,
a headline is traded at the close of the first trading day *after* its
publication day (``lag=1``), and ``fwd_return`` runs from that close to the
close ``horizon`` trading days later.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .anonymize import name_variants
from .data import Aliases

USER_AGENT = "llm-blindfold (research; +https://github.com/JayanJuneja/llm-blindfold)"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1={p1}&period2={p2}&interval=1d&events=div,split"
NEWS_URL = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-^=]{0,14}$")


class FetchError(RuntimeError):
    pass


# ------------------------------------------------------------------ transport

class Fetcher:
    """GET with a disk cache, a polite delay between requests and a few retries."""

    def __init__(self, cache_dir: Optional[str] = ".blindfold_fetch", delay: float = 1.0, timeout: float = 30):
        self.cache = Path(cache_dir) if cache_dir else None
        self.delay, self.timeout = delay, timeout
        self._last = 0.0
        self.requests = 0
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def get(self, url: str) -> bytes:
        path = self.cache / hashlib.sha256(url.encode()).hexdigest()[:32] if self.cache else None
        if path and path.exists():
            return path.read_bytes()
        err: Optional[Exception] = None
        for attempt in range(4):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body = r.read()
                self.requests += 1
                if path:
                    path.write_bytes(body)
                return body
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return e.read()  # Yahoo answers unknown symbols with a 404 JSON body
                err = e
                if e.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError) as e:
                err = e
            time.sleep(2 ** attempt)
        raise FetchError(f"could not fetch {url.split('?')[0]}: {err}")


# ------------------------------------------------------------------ prices

def parse_chart(body: bytes, ticker: str = "") -> Tuple[pd.Series, Dict[str, str]]:
    """Yahoo chart JSON -> (adjusted close indexed by trading day, meta)."""
    try:
        data = json.loads(body)
    except ValueError:
        raise FetchError(f"{ticker}: price service returned something that is not JSON")
    chart = data.get("chart") or {}
    if chart.get("error") or not chart.get("result"):
        desc = (chart.get("error") or {}).get("description", "no data")
        raise FetchError(f"{ticker}: no prices ({desc})")
    res = chart["result"][0]
    meta = res.get("meta", {})
    ts = res.get("timestamp") or []
    ind = res.get("indicators", {})
    closes = (ind.get("adjclose") or [{}])[0].get("adjclose") or (ind.get("quote") or [{}])[0].get("close") or []
    if not ts or not closes:
        raise FetchError(f"{ticker}: no prices in that date range")
    offset = int(meta.get("gmtoffset", 0))
    days = pd.to_datetime([t + offset for t in ts], unit="s").normalize()
    s = pd.Series(closes, index=days, dtype=float).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    info = {"name": meta.get("longName") or meta.get("shortName") or ticker,
            "short": meta.get("shortName") or "", "exchange": meta.get("fullExchangeName", "")}
    return s, info


def fetch_prices(ticker: str, start, end, fetcher: Fetcher, pad_days: int = 20) -> Tuple[pd.Series, Dict[str, str]]:
    p1 = int(pd.Timestamp(start).tz_localize("UTC").timestamp())
    p2 = int((pd.Timestamp(end) + pd.Timedelta(days=pad_days)).tz_localize("UTC").timestamp())
    return parse_chart(fetcher.get(YAHOO_URL.format(ticker=urllib.parse.quote(ticker), p1=p1, p2=p2)), ticker)


# ------------------------------------------------------------------ headlines

def parse_rss(body: bytes) -> List[Dict[str, str]]:
    """Google News RSS -> [{date, title, source}]. The ' - Source' suffix is removed from titles."""
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        raise FetchError("news service returned something that is not RSS (rate limited?)")
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        source = (it.findtext("source") or "").strip()
        when = it.findtext("pubDate")
        if not title or not when:
            continue
        if source and title.endswith(" - " + source):
            title = title[: -len(source) - 3].rstrip()
        try:
            day = parsedate_to_datetime(when).astimezone(timezone.utc).date()
        except (TypeError, ValueError):
            continue
        out.append({"date": day.isoformat(), "title": title, "source": source})
    return out


def news_query(ticker: str, name: str) -> str:
    """'Apple Inc.' -> '"Apple" stock'. Falls back to the ticker when the name is empty."""
    base = name_variants(name)[-1] if name else ""
    return f'"{base}" stock' if base and base.upper() != ticker else f'"{ticker}" stock'


def fetch_headlines(query: str, start, end, fetcher: Fetcher, window_days: int = 30) -> List[Dict[str, str]]:
    """Walk [start, end] in windows so each request stays under the feed's ~100-item limit."""
    lo, end = pd.Timestamp(start), pd.Timestamp(end)
    seen, out = set(), []
    while lo <= end:
        hi = min(lo + pd.Timedelta(days=window_days), end + pd.Timedelta(days=1))
        q = f"{query} after:{lo.date()} before:{hi.date()}"
        for h in parse_rss(fetcher.get(NEWS_URL.format(q=urllib.parse.quote_plus(q)))):
            key = h["title"].lower()
            if key not in seen and str(lo.date()) <= h["date"] <= str(end.date()):
                seen.add(key)
                out.append(h)
        lo = hi
    return out


# ------------------------------------------------------------------ assembly

def align(headlines: Sequence[Dict[str, str]], prices: pd.Series, horizon: int = 1, lag: int = 1) -> List[Tuple[str, float]]:
    """For each headline: (trade date, forward return), or None when prices don't cover it.

    The trade date is the first trading day strictly after the publication day
    (lag=1) or on/after it (lag=0); the return is close-to-close over `horizon` days.
    """
    days = prices.index
    vals = prices.to_numpy()
    out = []
    for h in headlines:
        d = pd.Timestamp(h["date"])
        i = int(days.searchsorted(d, side="right" if lag else "left"))
        j = i + horizon
        out.append((str(days[i].date()), float(vals[j] / vals[i] - 1)) if j < len(days) else None)
    return out


def build_dataset(tickers: Sequence[str], start, end, horizon: int = 1, lag: int = 1, window_days: int = 30,
                  fetcher: Optional[Fetcher] = None, progress: Optional[Callable[[str], None]] = None
                  ) -> Tuple[pd.DataFrame, Aliases]:
    """Fetch headlines and prices for each ticker; return (dataset, aliases)."""
    fetcher = fetcher or Fetcher()
    say = progress or (lambda m: None)
    tickers = [t.strip().upper() for t in tickers if t.strip()]
    bad = [t for t in tickers if not TICKER_RE.match(t)]
    if bad:
        raise FetchError(f"not a ticker: {', '.join(bad)}")
    if not tickers:
        raise FetchError("give at least one ticker")
    if pd.Timestamp(start) >= pd.Timestamp(end):
        raise FetchError("start must be before end")
    rows, aliases, skipped = [], {}, []
    for k, t in enumerate(tickers, 1):
        say(f"[{k}/{len(tickers)}] {t}: prices")
        try:
            prices, info = fetch_prices(t, start, end, fetcher)
        except FetchError as e:
            skipped.append(str(e))
            say(f"  skipped: {e}")
            continue
        say(f"[{k}/{len(tickers)}] {t}: headlines for {info['name']}")
        heads = fetch_headlines(news_query(t, info["name"]), start, end, fetcher, window_days)
        kept = 0
        for h, a in zip(heads, align(heads, prices, horizon, lag)):
            if a:
                rows.append({"date": a[0], "ticker": t, "company": info["name"], "text": h["title"],
                             "fwd_return": a[1], "published": h["date"], "source": h["source"]})
                kept += 1
        extra = [v for v in name_variants(info["short"]) if info["short"]] if info["short"] != info["name"] else []
        if extra:
            aliases[t] = extra
        say(f"  {kept} headlines")
    if not rows:
        raise FetchError("no usable headlines. " + " ".join(skipped))
    df = pd.DataFrame(rows).sort_values(["date", "ticker"]).reset_index(drop=True)
    return df, aliases


def save(df: pd.DataFrame, aliases: Aliases, path) -> Tuple[Path, Path]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    a = p.with_name(p.stem + "_aliases.json")
    a.write_text(json.dumps(aliases, indent=2))
    return p, a
