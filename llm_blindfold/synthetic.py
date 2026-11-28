"""A fictional market for demos and tests.

Thirty invented companies, three years of headlines. Every headline carries a
weak but real sentiment signal: forward returns are a small multiple of the
headline's tone plus a lot of noise, so a model that reads tone honestly earns
an information coefficient around 0.1. That is roughly what published LLM
sentiment strategies report, and it is far below what a model that remembers
outcomes can show.

Some companies list late and some delist early, so the survivorship check has
something real to look at.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Aliases

# (ticker, company, aliases). All fictional.
COMPANIES = [
    ("HLVR", "Halvorsen Robotics Inc.", ["the Oslo-based robot maker"]),
    ("BRMT", "Brightmoor Textiles", ["the Leicester mill group"]),
    ("QNTL", "Quintal Pharmaceuticals", ["the Basel drug developer"]),
    ("ODRA", "Odra Freight Corp.", ["the Wroclaw logistics firm"]),
    ("MRSK", "Marsk Semiconductor", ["the Eindhoven chipmaker"]),
    ("TLWD", "Tallwood Homes", ["the Oregon homebuilder"]),
    ("CPRN", "Capernaum Foods", ["the Galilee snack maker"]),
    ("VSTL", "Vestal Energy plc", ["the North Sea driller"]),
    ("KORB", "Korbin Aerospace", ["the Wichita jet-parts supplier"]),
    ("NIMB", "Nimbus Cloudworks", ["the Austin hosting provider"]),
    ("PLGR", "Pellegrino Motors", ["the Turin carmaker"]),
    ("SAXF", "Saxifrage Biotech", ["the Cambridge gene-therapy start-up"]),
    ("DUNE", "Dunmore Retail Group", ["the Belfast department-store chain"]),
    ("GRNT", "Granite Ridge Mining", ["the Nevada gold miner"]),
    ("AVLN", "Avalon Insurance Holdings", ["the Bermuda reinsurer"]),
    ("FJRD", "Fjordline Shipping", ["the Bergen ferry operator"]),
    ("LUMA", "Lumacore Lighting", ["the Malmo LED maker"]),
    ("TRSK", "Tarsk Telecom", ["the Tallinn mobile carrier"]),
    ("WYND", "Wyndham Vale Water", ["the Yorkshire water utility"]),
    ("PXEL", "Pixelforge Games", ["the Montreal game studio"]),
    ("CRDL", "Cordell Banking Corp.", ["the Ohio regional lender"]),
    ("ZPHR", "Zephyr Wind Systems", ["the Aarhus turbine maker"]),
    ("MDNA", "Medina Health", ["the Phoenix hospital operator"]),
    ("BLKF", "Blackfen Chemicals", ["the Rotterdam chemicals group"]),
    ("ORCV", "Orchard Valley Farms", ["the Fresno almond grower"]),
    ("SNTR", "Sentinel Security Ltd", ["the Leeds alarm installer"]),
    ("RVNS", "Ravenscar Hotels", ["the Edinburgh hotel chain"]),
    ("TESO", "Tesoro Payments", ["the Lisbon fintech"]),
    ("KLDN", "Kildone Paper Co.", ["the Quebec pulp producer"]),
    ("ARLO", "Arlo Batteries", ["the Nagoya cell maker"]),
]

# Tone buckets. The honest mock reads exactly these words.
LEXICON = {
    "soars": 1.0, "surges": 1.0, "blowout": 1.0, "record": 1.0, "skyrockets": 1.0,
    "gains": 0.5, "edges": 0.5, "upbeat": 0.5, "upgrade": 0.5, "beats": 0.5, "firmer": 0.5,
    "slips": -0.5, "cautious": -0.5, "downgrade": -0.5, "misses": -0.5, "softer": -0.5,
    "plunges": -1.0, "tumbles": -1.0, "warning": -1.0, "probe": -1.0, "collapses": -1.0,
}

PHRASES = {
    1.0: ["surges after record quarterly profit", "soars on blowout guidance",
          "skyrockets as record orders pour in", "surges after record contract win"],
    0.5: ["edges up after upbeat outlook", "gains as broker issues upgrade",
          "edges up after sales beats forecasts", "gains on firmer demand"],
    0.0: ["holds annual shareholder meeting", "names new chief financial officer",
          "confirms date of investor day", "completes previously announced refinancing",
          "opens new regional office"],
    -0.5: ["slips after cautious outlook", "slips as broker issues downgrade",
           "slips after revenue misses forecasts", "slips on softer demand"],
    -1.0: ["plunges after profit warning", "tumbles as regulators open probe",
           "collapses after profit warning", "tumbles on accounting probe"],
}

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]


def make_dataset(
    start: str = "2021-01-04",
    end: str = "2023-12-29",
    news_prob: float = 0.13,
    beta: float = 0.0025,
    noise: float = 0.02,
    seed: int = 11,
):
    """Return (frame, aliases). Columns: date, ticker, company, text, fwd_return.

    fwd_return is the next-day return: beta * tone + market + idiosyncratic noise.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n_dates = len(dates)
    market = rng.normal(0.0003, 0.008, n_dates)

    life = {}
    for i, (t, _, _) in enumerate(COMPANIES):
        first, last = 0, n_dates - 1
        if i % 7 == 3:   # late listings
            first = int(rng.integers(n_dates // 6, n_dates // 2))
        if i % 6 == 4:   # delistings, failures, takeovers
            last = int(rng.integers(n_dates // 3, n_dates - n_dates // 5))
        life[t] = (first, max(last, first + 120))

    tones = np.array(sorted(PHRASES))
    tone_p = np.array([0.12, 0.2, 0.36, 0.2, 0.12])
    rows = []
    for d_i, d in enumerate(dates):
        for c_i, (t, name, al) in enumerate(COMPANIES):
            first, last = life[t]
            if not (first <= d_i <= last) or rng.random() > news_prob:
                continue
            tone = float(rng.choice(tones, p=tone_p))
            phrase = PHRASES[tone][int(rng.integers(len(PHRASES[tone])))]
            short = name.replace(" Inc.", "").replace(" Corp.", "").replace(" plc", "").replace(" Ltd", "").replace(" Co.", "")
            subject = [name, f"{short} ({t})", f"${t}", al[0][0].upper() + al[0][1:], f"Shares of {short}"][int(rng.integers(5))]
            tail = ["", "", f" in Q{(d.month - 1) // 3 + 1} {d.year}", f" on {MONTH_NAMES[d.month - 1]} {d.day}",
                    f" for fiscal {d.year}", f", {d.strftime('%A')}"][int(rng.integers(6))]
            text = f"{subject} {phrase}{tail}"
            if rng.random() < 0.15:
                peer = COMPANIES[int(rng.integers(len(COMPANIES)))]
                if peer[0] != t:
                    text += f"; peer {peer[1]} also in focus"
            ret = beta * tone + market[d_i] + noise * rng.standard_normal()
            rows.append((d, t, name, text, ret))

    df = pd.DataFrame(rows, columns=["date", "ticker", "company", "text", "fwd_return"])
    aliases: Aliases = {t: list(al) for t, _, al in COMPANIES}
    return df, aliases
