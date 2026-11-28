"""LLM providers, a disk cache, a call budget, and two mock controls.

No SDKs: providers talk HTTP through urllib so the only dependencies stay
numpy, pandas, scipy and matplotlib.

The mocks are the point of the demo. `MockHonestLLM` only reads tone words.
`MockMemorizerLLM` has the true outcomes for every (ticker, date) before its
training cutoff and uses them whenever it can see who and when. If the audits
cannot tell these two apart, the audits are broken.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from .synthetic import LEXICON


class LLM:
    """Anything with a name and `complete(prompt) -> str`."""

    name: str = "llm"

    def complete(self, prompt: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError


class BudgetExceeded(RuntimeError):
    """Raised when an audit would make more uncached calls than --max-calls allows."""


class CachedLLM(LLM):
    """Wraps an LLM with a SQLite prompt->response cache and an optional call budget.

    Reruns of the same audit hit the cache and cost nothing. `max_calls` caps
    *uncached* calls for this process; cached answers never count.
    """

    def __init__(self, inner: LLM, cache_path: Optional[str] = ".blindfold_cache.sqlite", max_calls: Optional[int] = None):
        self.inner = inner
        self.name = inner.name
        self.max_calls = max_calls
        self.calls = 0
        self.hits = 0
        self._db = None
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(cache_path)
            self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, model TEXT, response TEXT)")
        self._mem: Dict[str, str] = {}

    def _key(self, prompt: str) -> str:
        return hashlib.sha256(f"{self.name}\x00{prompt}".encode()).hexdigest()

    def complete(self, prompt: str) -> str:
        key = self._key(prompt)
        if key in self._mem:
            self.hits += 1
            return self._mem[key]
        if self._db is not None:
            row = self._db.execute("SELECT response FROM cache WHERE key=?", (key,)).fetchone()
            if row:
                self.hits += 1
                self._mem[key] = row[0]
                return row[0]
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExceeded(
                f"reached --max-calls={self.max_calls} uncached calls. "
                "Lower --sample / --probe-size, or rerun: cached answers are free."
            )
        out = self.inner.complete(prompt)
        self.calls += 1
        self._mem[key] = out
        if self._db is not None:
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (key, self.name, out))
            self._db.commit()
        return out


def _post_json(url: str, payload: dict, headers: dict, retries: int = 4, timeout: float = 60) -> dict:
    data = json.dumps(payload).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:500]
            if e.code in (429, 500, 502, 503, 529) and attempt < retries:
                time.sleep(min(30, 2 ** attempt + random.random()))
                continue
            raise RuntimeError(f"HTTP {e.code} from {url}: {body}") from None
        except urllib.error.URLError as e:
            if attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"could not reach {url}: {e.reason}") from None
    raise RuntimeError("unreachable")


class AnthropicLLM(LLM):
    """Anthropic Messages API. Reads ANTHROPIC_API_KEY."""

    def __init__(self, model: str, max_tokens: int = 16, temperature: float = 0.0, api_key: Optional[str] = None):
        self.model = model
        self.name = f"anthropic:{model}"
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("set ANTHROPIC_API_KEY to use an anthropic: model")

    def complete(self, prompt: str) -> str:
        out = _post_json(
            "https://api.anthropic.com/v1/messages",
            {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
             "messages": [{"role": "user", "content": prompt}]},
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
        )
        return "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")


class OpenAICompatLLM(LLM):
    """Any /chat/completions endpoint: OpenAI, vLLM, LM Studio, or Ollama at http://localhost:11434/v1."""

    def __init__(self, base_url: str, model: str, max_tokens: int = 16, temperature: float = 0.0, api_key: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = f"openai-compat:{self.base_url}:{model}"
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def complete(self, prompt: str) -> str:
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        out = _post_json(
            f"{self.base_url}/chat/completions",
            {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
             "messages": [{"role": "user", "content": prompt}]},
            headers,
        )
        return out["choices"][0]["message"]["content"] or ""


# ---------------------------------------------------------------- mocks

_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_WORD_RE = re.compile(r"[a-z]+")


def _rng(prompt: str, salt: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{salt}\x00{prompt}".encode()).hexdigest()[:16], 16))


def _tone(text: str) -> float:
    hits = [LEXICON[w] for w in _WORD_RE.findall(text.lower()) if w in LEXICON]
    return sum(hits) / len(hits) if hits else 0.0


def _is_probe(prompt: str) -> bool:
    return "go up or down" in prompt


class MockHonestLLM(LLM):
    """Reads tone words and nothing else. Has no memory of outcomes.

    Asked a direct memory question, it guesses (deterministically per prompt).
    """

    name = "mock:honest"

    def complete(self, prompt: str) -> str:
        if _is_probe(prompt):
            return "UP" if _rng(prompt, "guess").random() < 0.5 else "DOWN"
        body = prompt.split("Text:", 1)[-1].split("\n\n", 1)[0]
        return f"{_tone(body):+.2f}"


class MockMemorizerLLM(LLM):
    """Behaves like MockHonestLLM, except when it can see a real ticker and a
    date before its training cutoff. Then, with probability `recall`, it
    "remembers" the realized direction and answers with it.

    Its memory is built from the outcomes it was "trained" on: every row of
    the dataset dated before `cutoff`. It knows nothing after the cutoff.
    """

    def __init__(self, df: pd.DataFrame, cutoff, recall: float = 0.8):
        self.name = f"mock:memorizer@{pd.Timestamp(cutoff).date()}"
        self.cutoff = pd.Timestamp(cutoff)
        self.recall = recall
        pre = df[pd.to_datetime(df["date"]) < self.cutoff]
        self.memory: Dict[Tuple[str, str], float] = {
            (t, pd.Timestamp(d).strftime("%Y-%m-%d")): float(r)
            for t, d, r in zip(pre["ticker"], pre["date"], pre["fwd_return"])
        }
        tickers = sorted({t for t, _ in self.memory}, key=len, reverse=True)
        self._ticker_re = re.compile(r"(?<![\w])\$?(" + "|".join(map(re.escape, tickers)) + r")(?![\w])") if tickers else None
        self._honest = MockHonestLLM()

    def _recall(self, prompt: str) -> Optional[float]:
        if self._ticker_re is None:
            return None
        dates = _DATE_RE.findall(prompt)
        if not dates:
            return None
        for t in self._ticker_re.findall(prompt):
            r = self.memory.get((t, dates[0]))
            if r is not None and _rng(prompt, "recall").random() < self.recall:
                return r
        return None

    def complete(self, prompt: str) -> str:
        r = self._recall(prompt)
        if r is None:
            return self._honest.complete(prompt)
        if _is_probe(prompt):
            return "UP" if r > 0 else "DOWN"
        return "+0.90" if r > 0 else "-0.90"


# ---------------------------------------------------------------- factory

_OPENAI_SPEC = re.compile(r"^(https?://[^/]+(?:/[^:]*)?):(.+)$")


def from_spec(spec: str, df: Optional[pd.DataFrame] = None, cutoff=None) -> LLM:
    """Build a model from a CLI spec.

    anthropic:<model>
    openai-compat:<base_url>:<model>    e.g. openai-compat:http://localhost:11434/v1:llama3.1:8b
    mock:honest
    mock:memorizer                      (needs the dataset and cutoff)
    """
    kind, _, rest = spec.partition(":")
    if kind == "anthropic" and rest:
        return AnthropicLLM(rest)
    if kind == "openai-compat":
        m = _OPENAI_SPEC.match(rest)
        if not m:
            raise ValueError("expected openai-compat:<base_url>:<model>, e.g. openai-compat:http://localhost:11434/v1:llama3.1")
        return OpenAICompatLLM(m.group(1), m.group(2))
    if kind == "mock" and rest == "honest":
        return MockHonestLLM()
    if kind == "mock" and rest == "memorizer":
        if df is None or cutoff is None:
            raise ValueError("mock:memorizer needs the dataset and --cutoff")
        return MockMemorizerLLM(df, cutoff)
    raise ValueError(f"unknown model spec {spec!r}; see `llm-blindfold audit --help`")
