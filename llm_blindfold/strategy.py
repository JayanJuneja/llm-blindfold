"""Strategies turn a Context into a signal in [-1, 1].

Two adapters cover most cases:

* `LLMSentimentStrategy` prompts a model with a template and parses a number.
* `FunctionStrategy` wraps any callable `f(context) -> float`.

The blindfold test needs a text-in, signal-out hook: it has to be able to
swap the real text for the anonymized text and rerun. A multi-agent framework
that fetches its own news and prices by ticker cannot be blindfolded from the
outside, because it would simply look the company up again.
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional, Sequence

import numpy as np

from .data import Context
from .llm import LLM

DEFAULT_TEMPLATE = """You are scoring news for a research backtest. Judge only the information below.

Date: {date}
Company: {company} ({ticker})
Text: {text}

On a scale from -1 (very bad for the stock over the next few days) to +1 (very good), what is your score? Reply with one number only."""

_NUM = re.compile(r"[-+−]?\s?(?:\d+(?:\.\d*)?|\.\d+)")


def parse_signal(reply: str) -> Optional[float]:
    """Pull a score in [-1, 1] out of a free-text reply.

    Handles "+0.4", "-.3", "Score: 0.25/1", "0.7 (positive)", unicode minus,
    and a bare 'positive/negative/neutral'. Values outside [-1, 1] that look
    like a 1-10 or percentage scale are rescaled; anything else is clipped.
    """
    if reply is None:
        return None
    s = reply.strip().replace("−", "-")
    m = _NUM.search(s)
    if m:
        x = float(m.group(0).replace(" ", ""))
        tail = s[m.end():m.end() + 4]
        if tail.startswith("%"):
            x /= 100.0
        elif tail.startswith("/10"):
            x = (x - 5) / 5
        elif tail.startswith("/100"):
            x = (x - 50) / 50
        return float(np.clip(x, -1.0, 1.0))
    low = s.lower()
    for word, val in (("negative", -0.5), ("bearish", -0.5), ("positive", 0.5), ("bullish", 0.5), ("neutral", 0.0)):
        if word in low:
            return val
    return None


class Strategy:
    name = "strategy"

    def signal(self, ctx: Context) -> float:  # pragma: no cover - interface
        raise NotImplementedError

    def signals(self, ctxs: Sequence[Context]) -> np.ndarray:
        return np.array([self.signal(c) for c in ctxs], dtype=float)


class FunctionStrategy(Strategy):
    """Wrap any callable `f(context) -> float`.

    Example, wrapping an existing pipeline that can take text directly:

        def my_signal(ctx):
            report = my_agents.analyze(headline=ctx.text, as_of=ctx.date)
            return {"BUY": 1.0, "HOLD": 0.0, "SELL": -1.0}[report.decision]

        strategy = FunctionStrategy(my_signal, name="my-agents")
    """

    def __init__(self, fn: Callable[[Context], float], name: str = "function"):
        self.fn = fn
        self.name = name

    def signal(self, ctx: Context) -> float:
        return float(np.clip(self.fn(ctx), -1.0, 1.0))


class LLMSentimentStrategy(Strategy):
    """Prompt an LLM for a sentiment score and parse it.

    Unparseable replies score 0 and are counted in `parse_failures`.
    Wrap the model in `CachedLLM` so reruns are free.
    """

    def __init__(self, llm: LLM, template: str = DEFAULT_TEMPLATE):
        self.llm = llm
        self.template = template
        self.name = f"sentiment[{llm.name}]"
        self.parse_failures = 0
        self.failed_examples: List[str] = []

    def prompt(self, ctx: Context) -> str:
        return self.template.format(
            date=ctx.date if ctx.date else "(withheld)",
            company=ctx.company, ticker=ctx.ticker, text=ctx.text,
        )

    def signal(self, ctx: Context) -> float:
        reply = self.llm.complete(self.prompt(ctx))
        x = parse_signal(reply)
        if x is None:
            self.parse_failures += 1
            if len(self.failed_examples) < 5:
                self.failed_examples.append(reply[:120])
            return 0.0
        return x
