"""Replace company identifiers with neutral IDs and mask explicit dates.

Following Glasserman & Lin (2023), the blindfolded text keeps everything a
reader needs to judge sentiment ("profit warning", "beats estimates") but
removes what a model needs to look up a memorized outcome: who and when.

Masking is never perfect. Context can still give a company away ("the
Cupertino iPhone maker"), which is why aliases exist and why
`scan_residual` runs after every anonymization.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from .data import Aliases

CORPORATE_SUFFIXES = (
    "incorporated", "inc", "corporation", "corp", "company", "co", "limited", "ltd",
    "plc", "llc", "holdings", "holding", "group", "sa", "ag", "nv", "se", "lp",
)

MONTHS = (
    "January", "February", "March", "April", "June", "July", "August",
    "September", "October", "November", "December",
)
MONTH_ABBR = ("Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Oct", "Nov", "Dec")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

_MONTH_ALT = "|".join(MONTHS + ("May",))
_ABBR_ALT = "|".join(MONTH_ABBR)
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_YEAR = r"(?:19|20)\d{2}"

# Order matters: the most specific patterns run first.
DATE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b" + _YEAR + r"-\d{2}-\d{2}\b"), "[DATE]"),
    (re.compile(r"\b\d{1,2}/\d{1,2}/(?:" + _YEAR + r"|\d{2})\b"), "[DATE]"),
    (re.compile(r"\b(?:" + _MONTH_ALT + r"|(?:" + _ABBR_ALT + r")\.?)\s+" + _DAY + r",?\s+" + _YEAR + r"\b"), "[DATE]"),
    (re.compile(r"\b" + _DAY + r"\s+(?:" + _MONTH_ALT + r"|(?:" + _ABBR_ALT + r")\.?),?\s+" + _YEAR + r"\b"), "[DATE]"),
    (re.compile(r"\b(?:" + _MONTH_ALT + r"|(?:" + _ABBR_ALT + r")\.?)\s+" + _DAY + r"\b(?!\s*%)"), "[DATE]"),
    (re.compile(r"\b(?:" + _MONTH_ALT + r"|(?:" + _ABBR_ALT + r")\.?)\s+" + _YEAR + r"\b"), "[MONTH]"),
    (re.compile(r"\b[Qq][1-4]\s*(?:FY)?\s*'?(?:" + _YEAR + r"|\d{2})\b"), "[PERIOD]"),
    (re.compile(r"\b(?:first|second|third|fourth)[- ]quarter(?:\s+(?:of\s+)?" + _YEAR + r")?\b", re.I), "[PERIOD]"),
    (re.compile(r"\b[HhQq][1-4]\b"), "[PERIOD]"),
    (re.compile(r"\bFY\s?'?(?:" + _YEAR + r"|\d{2})\b"), "[YEAR]"),
    (re.compile(r"\b" + _YEAR + r"s?\b"), "[YEAR]"),
    (re.compile(r"\b(?:" + "|".join(MONTHS) + r")\b"), "[MONTH]"),
    # "May" is also a verb; only mask it where it clearly names the month.
    (re.compile(r"(\b(?:in|In|since|Since|by|By|early|late|mid|until|from|of)\s)May\b"), r"\1[MONTH]"),
    (re.compile(r"\b(?:" + "|".join(WEEKDAYS) + r")\b"), "[DAY]"),
]

RESIDUAL_DATE = re.compile(r"\b" + _YEAR + r"\b|\b" + _YEAR + r"-\d{2}-\d{2}\b")


GENERIC_FIRST_WORDS = {
    "the", "general", "american", "united", "national", "first", "international", "global", "new", "royal",
    "standard", "advanced", "applied", "digital", "southern", "northern", "western", "eastern", "pacific",
    "atlantic", "central", "capital", "american", "british", "china", "japan", "bank", "energy", "health",
}


def short_name(name: str) -> Optional[str]:
    """Distinctive first word of a multi-word name ('Halvorsen Robotics' -> 'Halvorsen'), else None."""
    words = name_variants(name)[-1].split()
    if len(words) < 2:
        return None
    w = words[0].strip(",.")
    if len(w) < 4 or not w[0].isupper() or w.lower() in GENERIC_FIRST_WORDS:
        return None
    return w


def name_variants(name: str) -> List[str]:
    """'Halvorsen Robotics Inc.' -> ['Halvorsen Robotics Inc.', 'Halvorsen Robotics']."""
    out = [name.strip()]
    words = name.replace(",", " ").split()
    while words and words[-1].lower().strip(".&") in CORPORATE_SUFFIXES:
        words = words[:-1]
        if words:
            out.append(" ".join(words))
    return [v for v in dict.fromkeys(out) if len(v) >= 2]


@dataclass
class Anonymizer:
    """Maps every known company in a universe to a neutral ID.

    IDs are assigned in a seeded random order, so "Company 1" carries no
    hint of alphabetical position or listing date.
    """

    companies: Dict[str, str]                       # ticker -> company name
    aliases: Aliases = field(default_factory=dict)  # ticker -> extra names
    seed: int = 7
    mask_dates: bool = True

    def __post_init__(self) -> None:
        tickers = sorted(self.companies)
        rng = random.Random(self.seed)
        order = tickers[:]
        rng.shuffle(order)
        self.ids = {t: i + 1 for i, t in enumerate(order)}
        self._name_patterns: List[Tuple[re.Pattern, str]] = []
        names: List[Tuple[str, str]] = []
        for t in tickers:
            for n in name_variants(self.companies[t]) + list(self.aliases.get(t, [])):
                names.append((n, t))
        # Longest first so "Halvorsen Robotics" wins over "Halvorsen".
        for n, t in sorted(set(names), key=lambda x: -len(x[0])):
            pat = re.compile(r"(?<![\w$])" + re.escape(n) + r"(?![\w])", re.I)
            self._name_patterns.append((pat, self.company_label(t)))
        # Bare short names last, case-sensitive, so "Halvorsen said" is caught but "granite" stays.
        for t in tickers:
            sn = short_name(self.companies[t])
            if sn:
                self._name_patterns.append((re.compile(r"(?<![\w$])" + re.escape(sn) + r"(?![\w])"), self.company_label(t)))
        self._ticker_patterns: List[Tuple[re.Pattern, str]] = []
        for t in sorted(tickers, key=len, reverse=True):
            e = re.escape(t)
            label = self.ticker_label(t)
            # $TICK, (TICK), NASDAQ:TICK, and bare TICK (case-sensitive, 2+ chars).
            self._ticker_patterns.append((re.compile(r"\$" + e + r"\b"), label))
            self._ticker_patterns.append((re.compile(r"\(\s*(?:[A-Z]+\s*:\s*)?" + e + r"\s*\)"), f"({label})"))
            self._ticker_patterns.append((re.compile(r"\b[A-Z]{2,8}\s*:\s*" + e + r"\b"), label))
            if len(t) >= 2:
                self._ticker_patterns.append((re.compile(r"(?<![\w$])" + e + r"(?![\w])"), label))

    @classmethod
    def from_frame(cls, df: pd.DataFrame, aliases: Optional[Aliases] = None, **kw) -> "Anonymizer":
        companies = df.drop_duplicates("ticker").set_index("ticker")["company"].to_dict()
        return cls(companies=companies, aliases=aliases or {}, **kw)

    def company_label(self, ticker: str) -> str:
        return f"Company {self.ids[ticker]}"

    def ticker_label(self, ticker: str) -> str:
        return f"CO{self.ids[ticker]}"

    def text(self, s: str) -> str:
        for pat, label in self._ticker_patterns:
            s = pat.sub(label, s)
        for pat, label in self._name_patterns:
            s = pat.sub(label, s)
        if self.mask_dates:
            s = mask_dates(s)
        return s

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Anonymized copy. `date` and `fwd_return` stay for scoring; the strategy never sees them."""
        out = df.copy()
        out["text"] = [self.text(t) for t in df["text"]]
        out["company"] = [self.company_label(t) for t in df["ticker"]]
        out["ticker"] = [self.ticker_label(t) for t in df["ticker"]]
        return out

    def identifiers(self) -> List[Tuple[str, str, bool]]:
        """(identifier, ticker, case_sensitive) for every known name, alias and ticker."""
        out = []
        for t, name in self.companies.items():
            if len(t) >= 2:
                out.append((t, t, True))
            for n in name_variants(name) + list(self.aliases.get(t, [])):
                out.append((n, t, False))
            sn = short_name(name)
            if sn:
                out.append((sn, t, True))
        return out


def mask_dates(s: str) -> str:
    for pat, label in DATE_PATTERNS:
        s = pat.sub(label, s)
    return s


@dataclass
class Leak:
    row: int
    identifier: str
    ticker: str
    snippet: str


def scan_residual(texts: Iterable[str], anonymizer: Anonymizer, check_dates: bool = True) -> List[Leak]:
    """Find identifiers that survived anonymization.

    Run on the anonymized text. Any hit means the blindfold has a hole the
    model could look through, so the blindfold test understates leakage.
    """
    pats = []
    for ident, t, cs in anonymizer.identifiers():
        flags = 0 if cs else re.I
        pats.append((re.compile(r"(?<![\w])" + re.escape(ident) + r"(?![\w])", flags), ident, t))
    leaks: List[Leak] = []
    for i, s in enumerate(texts):
        for pat, ident, t in pats:
            m = pat.search(s)
            if m:
                lo, hi = max(0, m.start() - 25), min(len(s), m.end() + 25)
                leaks.append(Leak(i, ident, t, s[lo:hi]))
        if check_dates:
            m = RESIDUAL_DATE.search(s)
            if m:
                lo, hi = max(0, m.start() - 25), min(len(s), m.end() + 25)
                leaks.append(Leak(i, m.group(0), "", s[lo:hi]))
    return leaks
