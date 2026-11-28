"""Report card: Markdown plus a self-contained HTML page with an embedded chart."""

from __future__ import annotations

import base64
import difflib
import html
import io
import json
import re
from datetime import date
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from . import __version__
from .audits import CLEAN, LIKELY, SOME, _fmt_p
from .pipeline import AuditReport

INK, MUTED, RULE, PAPER, COBALT = "#161A22", "#5B6475", "#CDD2DA", "#F6F7F9", "#2B47C9"
STATUS_LABEL = {"pass": "Pass", "warn": "Watch", "fail": "Flag"}
VERDICT_CLASS = {CLEAN: "clean", SOME: "some", LIKELY: "likely"}


# ------------------------------------------------------------------ formatting

def pct(x: float, signed: bool = True) -> str:
    if x != x:
        return "n/a"
    return f"{x:+.1%}" if signed else f"{x:.1%}"


def num(x: float, d: int = 3, signed: bool = False) -> str:
    if x != x:
        return "n/a"
    return f"{x:+.{d}f}" if signed else f"{x:.{d}f}"


# ------------------------------------------------------------------ chart

def chart_png(rep: AuditReport) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    r = rep.returns().fillna(0.0)
    cum = r.cumsum() * 100
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9.5})
    fig, ax = plt.subplots(figsize=(10, 4.1), dpi=200)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.axvspan(rep.cutoff, cum.index.max(), color="#E3E7EE", lw=0, zorder=0)
    ax.axvline(rep.cutoff, color=MUTED, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.axhline(0, color=RULE, lw=0.8, zorder=1)
    ax.plot(cum.index, cum["original"], color=INK, lw=1.6, zorder=3, label="Original (names and dates visible)")
    ax.plot(cum.index, cum["blindfolded"], color=COBALT, lw=1.6, zorder=3, label="Blindfolded")
    for col, c in (("original", INK), ("blindfolded", COBALT)):
        ax.scatter([cum.index[-1]], [cum[col].iloc[-1]], s=14, color=c, zorder=4)
        ax.annotate(f"{cum[col].iloc[-1]:+.0f}%", (cum.index[-1], cum[col].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=c, fontsize=9, fontweight="bold")
    ymax = ax.get_ylim()[1]
    ax.text(rep.cutoff, ymax, "  training cutoff  →  model has nothing to remember",
            va="top", ha="left", color=MUTED, fontsize=8.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(colors=MUTED, length=0, pad=6)
    ax.grid(axis="y", color=RULE, lw=0.5, alpha=0.6)
    ax.set_ylabel("cumulative return, summed", color=MUTED)
    ax.legend(loc="upper left", frameon=False, labelcolor=INK)
    ax.margins(x=0.01)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=PAPER)
    plt.close(fig)
    return buf.getvalue()


# ------------------------------------------------------------------ redaction diff

_TOK = re.compile(r"Company \d+|CO\d+|\[[A-Z]+\]|\$?\w+(?:[.'-]\w+)*|[^\w\s]|\s+")


def _diff(orig: str, blind: str) -> Tuple[str, str]:
    a, b = _TOK.findall(orig), _TOK.findall(blind)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    oa, ob = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        ta, tb = html.escape("".join(a[i1:i2])), html.escape("".join(b[j1:j2]))
        if op == "equal":
            oa.append(ta)
            ob.append(tb)
        else:
            if ta.strip():
                oa.append(f'<mark>{ta}</mark>')
            else:
                oa.append(ta)
            if tb.strip():
                ob.append(f'<span class="mask">{tb}</span>')
            else:
                ob.append(tb)
    merge = lambda t, tag, cls: re.sub(rf"</{tag}>(\s+)<{tag}{cls}>", r"\1", t)
    return merge("".join(oa), "mark", ""), merge("".join(ob), "span", ' class="mask"')


def _examples(rep: AuditReport, k: int = 4) -> List[Tuple[str, str, str]]:
    d, b = rep.data, rep.blind_data
    changed = np.flatnonzero((d["text"].values != b["text"].values))
    if len(changed) == 0:
        return []
    rng = np.random.default_rng(3)
    pick = sorted(rng.choice(changed, min(k, len(changed)), replace=False))
    out = []
    for i in pick:
        o, m = _diff(d["text"].iloc[i], b["text"].iloc[i])
        out.append((pd.Timestamp(d["date"].iloc[i]).strftime("%Y-%m-%d"), o, m))
    return out


# ------------------------------------------------------------------ markdown

def to_markdown(rep: AuditReport, chart_name: str = "chart.png") -> str:
    o, b, v = rep.original, rep.blind, rep.verdict
    bf, ct, pr, hy = rep.blindfold, rep.cutoff_result, rep.probe, rep.hygiene
    L = [
        f"# Look-ahead audit: {v.label}",
        "",
        f"Model `{rep.model}` · training cutoff **{rep.cutoff.date()}** · {o.n_rows} rows over {o.n_dates} dates · "
        f"llm-blindfold {__version__}",
        "",
        f"**Claimed annual return {pct(rep.claimed_return)} → after removing leakage {pct(rep.adjusted_return)}**",
        "",
        *[f"- {r}" for r in v.reasons],
        "",
        f"![Cumulative returns, original vs blindfolded]({chart_name})",
        "",
        "## Scorecard",
        "",
        "| | Original | Blindfolded |",
        "|---|---:|---:|",
        f"| Information coefficient | {num(o.ic)} | {num(b.ic)} |",
        f"| Hit rate | {pct(o.hit_rate, False)} | {pct(b.hit_rate, False)} |",
        f"| Annual return | {pct(o.ann_return)} | {pct(b.ann_return)} |",
        f"| Sharpe | {num(o.sharpe, 2)} | {num(b.sharpe, 2)} |",
        f"| Sharpe after {o.cost_bps:g} bps costs | {num(o.sharpe_after_costs, 2)} | {num(b.sharpe_after_costs, 2)} |",
        f"| Deflated Sharpe ({o.n_trials} trial{'s' if o.n_trials != 1 else ''}) | {num(o.deflated_sharpe, 2)} | {num(b.deflated_sharpe, 2)} |",
        "",
        "## Audits",
        "",
        f"### Blindfold test: {STATUS_LABEL[bf.status]}",
        "",
        bf.finding,
        "",
        "| | IC original | IC blindfolded | Gap | 95% CI |",
        "|---|---:|---:|---:|---|",
        f"| Before cutoff | {num(bf.pre.ic_original)} | {num(bf.pre.ic_blind)} | {num(bf.pre.ic_gap, signed=True)} | {num(bf.pre.ic_gap_ci[0], signed=True)} to {num(bf.pre.ic_gap_ci[1], signed=True)} |",
    ]
    if bf.post:
        L.append(f"| After cutoff | {num(bf.post.ic_original)} | {num(bf.post.ic_blind)} | {num(bf.post.ic_gap, signed=True)} | {num(bf.post.ic_gap_ci[0], signed=True)} to {num(bf.post.ic_gap_ci[1], signed=True)} |")
    L += [f"| **Leakage (diff-in-diff)** | | | **{num(bf.did_ic, signed=True)}** | {num(bf.did_ic_ci[0], signed=True)} to {num(bf.did_ic_ci[1], signed=True)}, p {_fmt_p(bf.did_p)} |",
          "", f"### Cutoff test: {STATUS_LABEL[ct.status]}", "", ct.finding, ""]
    if pr:
        L += [f"### Memory probe: {STATUS_LABEL[pr.status]}", "", pr.finding, ""]
    else:
        L += ["### Memory probe: skipped", "", "No language model was available to question directly.", ""]
    L += [f"### Hygiene: {STATUS_LABEL[hy.status]}", "",
          f"- Survivorship: {hy.survivorship_finding}", f"- Costs: {hy.cost_finding}", f"- Deflated Sharpe: {hy.dsr_finding}", ""]
    if v.notes:
        L += ["## Notes", "", *[f"- {n}" for n in v.notes], ""]
    L += ["---", "",
          "Research and evaluation output only. llm-blindfold does not trade, connect to brokers or give investment advice. "
          "A clean result means these tests found no memorization; it does not mean a strategy will make money.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------ html

CSS = r"""
:root{
  /* Layout: one 1040px column; a verdict slab, then the evidence in reading order. */
  --paper:#ECEEF2; --sheet:#F6F7F9; --ink:#161A22; --muted:#5B6475; --rule:#CDD2DA;
  --cobalt:#2B47C9; --mask:#161A22; --hit:#FFE49A;
  --clean:#1E6F55; --some:#A8660B; --likely:#B0261C;
  --f-display:"Archivo","Avenir Next Condensed","Arial Narrow",sans-serif;
  --f-body:"Newsreader","Charter","Iowan Old Style",Georgia,serif;
  --f-data:"JetBrains Mono","SF Mono",ui-monospace,Menlo,monospace;
  color-scheme:light;
}
*{box-sizing:border-box}
html{background:var(--paper)}
body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 var(--f-body);
  padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));
  -webkit-font-smoothing:antialiased}
.wrap{max-width:1040px;margin:0 auto;padding-block:40px 72px;display:grid;gap:56px}
.meta{display:flex;flex-wrap:wrap;gap:6px 22px;font:12px/1.4 var(--f-data);color:var(--muted);
  text-transform:uppercase;letter-spacing:.06em;border-bottom:1px solid var(--rule);padding-bottom:14px}
.meta b{color:var(--ink);font-weight:600}
h1,h2,h3{font-family:var(--f-display);font-stretch:75%;text-wrap:balance;margin:0;line-height:1}
h2{font-size:13px;font-stretch:100%;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);
  display:flex;align-items:center;gap:12px}
h2::after{content:"";flex:1;height:1px;background:var(--rule)}
.slab{display:grid;gap:34px}
.verdict-label{font:500 13px var(--f-data);letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:14px;
  display:flex;align-items:center;gap:10px}
.dot{width:10px;height:10px;border-radius:50%;background:var(--tone);display:inline-block;flex:none}
.verdict{font-size:clamp(48px,8.2vw,96px);font-weight:800;letter-spacing:-.01em;color:var(--tone);text-transform:uppercase;line-height:.9}
.clean{--tone:var(--clean)} .some{--tone:var(--some)} .likely{--tone:var(--likely)}
.pass{--tone:var(--clean)} .warn{--tone:var(--some)} .fail{--tone:var(--likely)}
.claim{border-left:3px solid var(--ink);padding-left:22px;display:flex;flex-wrap:wrap;gap:12px 56px;align-items:end}
.claim>div{display:grid;gap:6px}
.claim .k{font:12px var(--f-data);text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.claim .from{font:500 28px var(--f-data);color:var(--muted);text-decoration:line-through;text-decoration-thickness:2px;
  text-decoration-color:var(--tone);font-variant-numeric:tabular-nums}
.claim .to{font:600 52px/1 var(--f-data);font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.reasons{margin:0;padding:0;list-style:none;display:grid;gap:10px;max-width:68ch}
.reasons li{padding-left:22px;position:relative}
.reasons li::before{content:"";position:absolute;left:0;top:.7em;width:12px;height:2px;background:var(--tone)}
.saw{display:grid;grid-template-columns:96px minmax(0,1fr) minmax(0,1fr);border-top:1px solid var(--ink)}
.saw>div{padding:12px 16px 12px 0;border-bottom:1px solid var(--rule);min-width:0}
.saw .hd{font:600 11px var(--f-data);text-transform:uppercase;letter-spacing:.1em;color:var(--muted);padding-block:10px}
.saw .d{font:12px var(--f-data);color:var(--muted);padding-top:15px}
.saw mark{background:var(--hit);color:var(--ink);padding:0 2px;border-radius:2px}
.saw .mask{background:var(--mask);color:var(--sheet);font:500 .78em var(--f-data);padding:2px 6px;border-radius:2px;
  letter-spacing:.02em;white-space:nowrap}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
.tbl{overflow-x:auto}
th,td{padding:11px 14px;text-align:right;border-bottom:1px solid var(--rule);white-space:nowrap}
th:first-child,td:first-child{text-align:left;padding-left:0}
thead th{font:600 11px var(--f-data);text-transform:uppercase;letter-spacing:.1em;color:var(--muted);border-bottom:1px solid var(--ink)}
td{font:14px var(--f-data)}
td:first-child{font:16px var(--f-body)}
td.delta{color:var(--likely)}
figure{margin:0;display:grid;gap:10px}
figure img{width:100%;height:auto;display:block;border-radius:2px}
figcaption{font-size:14px;color:var(--muted);max-width:72ch}
.audits{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}
.audit{background:var(--sheet);border:1px solid var(--rule);border-top:4px solid var(--tone);padding:22px 22px 24px;
  display:grid;gap:12px;align-content:start;min-width:0}
.audit .top{display:flex;justify-content:space-between;align-items:baseline;gap:10px}
.audit h3{font-size:26px;font-weight:700}
.pill{font:600 11px var(--f-data);text-transform:uppercase;letter-spacing:.1em;color:var(--tone);
  border:1.5px solid var(--tone);padding:3px 8px;border-radius:999px;white-space:nowrap}
.big{font:600 34px/1 var(--f-data);font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.big small{display:block;font:12px/1.4 var(--f-data);letter-spacing:.04em;color:var(--muted);margin-top:6px;text-transform:uppercase}
.audit p{margin:0;font-size:15.5px}
.kv{display:grid;grid-template-columns:auto auto;justify-content:space-between;gap:4px 12px;font:12.5px var(--f-data);
  color:var(--muted);border-top:1px solid var(--rule);padding-top:10px;font-variant-numeric:tabular-nums}
.kv span:nth-child(even){color:var(--ink);text-align:right}
.hyg{display:grid;gap:0;border-top:1px solid var(--ink)}
.hyg>div{display:grid;grid-template-columns:150px minmax(0,1fr) auto;gap:18px;padding:14px 0;border-bottom:1px solid var(--rule);align-items:baseline}
.hyg .n{font:600 12px var(--f-data);text-transform:uppercase;letter-spacing:.08em}
.hyg p{margin:0;max-width:66ch}
.curve{display:flex;gap:16px;flex-wrap:wrap;font:12.5px var(--f-data);color:var(--muted);margin-top:8px}
.curve b{color:var(--ink);font-weight:600}
.notes{margin:0;padding-left:18px;display:grid;gap:8px;color:var(--muted);max-width:72ch}
.method{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:28px;font-size:15px;color:var(--muted)}
.method p{margin:0 0 10px}
.method b{color:var(--ink)}
footer{font:12px/1.6 var(--f-data);color:var(--muted);border-top:1px solid var(--rule);padding-top:16px}
@media (max-width:820px){
  .audits,.method{grid-template-columns:minmax(0,1fr)}
  .saw{grid-template-columns:minmax(0,1fr)}
  .saw .d{padding-bottom:0;border-bottom:0}
  .saw .hd:not(:first-child){display:none}
  .hyg>div{grid-template-columns:minmax(0,1fr)}
  .claim .to{font-size:40px}
}
@media print{body{background:#fff}.audit{break-inside:avoid}}
"""


def to_html(rep: AuditReport, png: bytes) -> str:
    o, b, v = rep.original, rep.blind, rep.verdict
    bf, ct, pr, hy = rep.blindfold, rep.cutoff_result, rep.probe, rep.hygiene
    vc = VERDICT_CLASS[v.label]
    e = html.escape
    img = base64.b64encode(png).decode()

    def row(label, a, c, delta=""):
        return f"<tr><td>{label}</td><td>{a}</td><td>{c}</td><td class='delta'>{delta}</td></tr>"

    def gap(x, y, d=3):
        if x != x or y != y:
            return ""
        g = x - y
        return f"{g:+.{d}f}" if abs(g) > 10 ** -d else "—"

    score = "".join([
        row("Information coefficient", num(o.ic), num(b.ic), gap(o.ic, b.ic)),
        row("Hit rate", pct(o.hit_rate, False), pct(b.hit_rate, False), f"{(o.hit_rate - b.hit_rate) * 100:+.1f} pts" if abs(o.hit_rate - b.hit_rate) > 1e-9 else "—"),
        row("Annual return", pct(o.ann_return), pct(b.ann_return), f"{(o.ann_return - b.ann_return) * 100:+.1f} pts" if abs(o.ann_return - b.ann_return) > 1e-9 else "—"),
        row("Sharpe ratio", num(o.sharpe, 2), num(b.sharpe, 2), gap(o.sharpe, b.sharpe, 2)),
        row(f"Sharpe after {o.cost_bps:g} bps costs", num(o.sharpe_after_costs, 2), num(b.sharpe_after_costs, 2), gap(o.sharpe_after_costs, b.sharpe_after_costs, 2)),
        row(f"Deflated Sharpe, {o.n_trials} trial{'s' if o.n_trials != 1 else ''}", num(o.deflated_sharpe, 2), num(b.deflated_sharpe, 2), gap(o.deflated_sharpe, b.deflated_sharpe, 2)),
    ])

    saw = "".join(f"<div class='d'>{d}</div><div>{a}</div><div>{m}</div>" for d, a, m in _examples(rep))
    leak_note = ""
    if bf.residual_leaks:
        leak_note = (f"<p><b>{bf.residual_leaks} identifier(s) survived masking.</b> "
                     + "; ".join(e(x) for x in bf.leak_examples) + "</p>")

    post_gap = num(bf.post.ic_gap, signed=True) if bf.post else "n/a"
    audits = [
        ("Blindfold", bf.status, f"{bf.did_ic:+.3f}", "IC lost to the blindfold, net of distraction", bf.finding,
         [("gap before cutoff", num(bf.pre.ic_gap, signed=True)), ("gap after cutoff", post_gap),
          ("95% CI", f"{num(bf.did_ic_ci[0], signed=True)} … {num(bf.did_ic_ci[1], signed=True)}"), ("p-value", _fmt_p(bf.did_p)),
          ("return leakage / yr", pct(bf.did_ret))]),
        ("Cutoff", ct.status, f"{num(ct.ic_pre)} → {num(ct.ic_post)}", "IC before → after the training cutoff", ct.finding,
         [("rows before / after", f"{ct.n_pre} / {ct.n_post}"), ("Sharpe before", num(ct.sharpe_pre, 2)),
          ("Sharpe after", num(ct.sharpe_post, 2)), ("p-value", _fmt_p(ct.p_value))]),
    ]
    if pr:
        audits.append(("Memory probe", pr.status, f"{pct(pr.acc_pre, False)}", "direct-recall accuracy before the cutoff (50% = guessing)",
                       pr.finding, [("accuracy after cutoff", pct(pr.acc_post, False)), ("questions before / after", f"{pr.n_pre} / {pr.n_post}"),
                                    ("p vs coin flip", _fmt_p(pr.p_pre)), ("p before > after", _fmt_p(pr.p_diff))]))
    else:
        audits.append(("Memory probe", "warn", "skipped", "no language model to question", "This strategy has no model attached, so the probe could not run. Pass probe_llm to run_audit to enable it.", []))

    cards = "".join(
        f"<article class='audit {st}'><div class='top'><h3>{t}</h3><span class='pill'>{STATUS_LABEL[st]}</span></div>"
        f"<div class='big'>{e(bigv)}<small>{e(cap)}</small></div><p>{e(f)}</p>"
        + (f"<div class='kv'>{''.join(f'<span>{e(k)}</span><span>{e(x)}</span>' for k, x in kv)}</div>" if kv else "")
        + "</article>"
        for t, st, bigv, cap, f, kv in audits)

    curve = "".join(f"<span>{int(k)} bps <b>{num(val, 2)}</b></span>" for k, val in hy.cost_curve.items())
    hyg = "".join(
        f"<div class='{st}'><span class='n'><span class='dot'></span> {n}</span><div><p>{e(f)}</p>{extra}</div><span class='pill'>{STATUS_LABEL[st]}</span></div>"
        for n, st, f, extra in (
            ("Survivorship", hy.survivorship_status, hy.survivorship_finding, ""),
            ("Costs", hy.cost_status, hy.cost_finding, f"<div class='curve'>Sharpe at {curve}</div>"),
            ("Deflated Sharpe", hy.dsr_status, hy.dsr_finding, ""),
        ))
    notes = "".join(f"<li>{e(n)}</li>" for n in v.notes)
    reasons = "".join(f"<li>{e(r)}</li>" for r in v.reasons)
    calls = f"{rep.llm_calls} new model calls, {rep.cache_hits} from cache" if (rep.llm_calls or rep.cache_hits) else "mock model, no API calls"

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Blindfold Audit · {e(rep.model)}</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&family=JetBrains+Mono:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,600&display=swap">
<style>{CSS}</style></head>
<body><main class="wrap {vc}">

<header class="meta">
  <span>llm-blindfold <b>{__version__}</b></span>
  <span>model <b>{e(rep.model)}</b></span>
  <span>training cutoff <b>{rep.cutoff.date()}</b></span>
  <span>sample <b>{o.n_rows:,} rows · {o.n_dates:,} dates</b></span>
  <span>generated <b>{date.today().isoformat()}</b></span>
</header>

<section class="slab">
  <div>
    <div class="verdict-label"><span class="dot"></span> Look-ahead verdict</div>
    <h1 class="verdict">{e(v.label)}</h1>
  </div>
  <div class="claim">
    <div><span class="k">Claimed annual return</span><span class="from">{pct(rep.claimed_return)}</span></div>
    <div><span class="k">After removing leakage</span><span class="to">{pct(rep.adjusted_return)}</span></div>
    <div><span class="k">Blindfolded annual return</span><span class="from" style="text-decoration:none">{pct(rep.blind.ann_return)}</span></div>
  </div>
</section>

<section style="display:grid;gap:18px">
  <h2>Why</h2>
  <ul class="reasons">{reasons}</ul>
</section>

<section style="display:grid;gap:18px">
  <h2>What the model saw</h2>
  <div class="saw"><div class="hd">Date</div><div class="hd">Original</div><div class="hd">Blindfolded</div>{saw}</div>
  {leak_note}
</section>

<section style="display:grid;gap:18px">
  <h2>Equity curve</h2>
  <figure><img alt="Cumulative returns of the original and blindfolded strategy, with the training cutoff marked" src="data:image/png;base64,{img}">
  <figcaption>Summed daily returns of a signal-weighted long-short book. Left of the dashed line, the model may have read about the outcomes. Right of it, it could not have. A memorizing model separates from its blindfolded self only on the left.</figcaption></figure>
</section>

<section style="display:grid;gap:18px">
  <h2>Scorecard</h2>
  <div class="tbl"><table><thead><tr><th>Metric</th><th>Original</th><th>Blindfolded</th><th>Difference</th></tr></thead><tbody>{score}</tbody></table></div>
</section>

<section style="display:grid;gap:18px">
  <h2>Audits</h2>
  <div class="audits">{cards}</div>
</section>

<section style="display:grid;gap:18px">
  <h2>Backtest hygiene</h2>
  <div class="hyg">{hyg}</div>
</section>

{"<section style='display:grid;gap:18px'><h2>Notes</h2><ul class='notes'>" + notes + "</ul></section>" if notes else ""}

<section style="display:grid;gap:18px">
  <h2>Method</h2>
  <div class="method">
    <div>
      <p><b>Blindfold.</b> Every ticker, company name and alias becomes a neutral ID and explicit dates are masked, following Glasserman &amp; Lin (2023). The gap between original and blindfolded performance before the cutoff mixes memory with a distraction effect; after the cutoff it is distraction only. Leakage is the difference of the two gaps.</p>
      <p><b>Cutoff.</b> Performance before and after the model's training cutoff on the original data. Supporting evidence only, because markets change.</p>
    </div>
    <div>
      <p><b>Memory probe.</b> The model is asked directly whether each stock rose or fell. Without memory that is a coin flip.</p>
      <p><b>Statistics.</b> Bootstrap over whole dates ({rep.settings.get('n_boot')} resamples). A test flags at p &lt; 0.01 with at least 0.02 IC of effect. Deflated Sharpe per Bailey &amp; López de Prado (2014).</p>
    </div>
  </div>
</section>

<footer>{e(calls)} · research and evaluation output only. llm-blindfold never trades, never connects to a broker and gives no investment advice. A clean result means these tests found no memorization, not that the strategy will make money.</footer>
</main></body></html>"""


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if (x != x or x in (float("inf"), float("-inf"))) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def write_report(rep: AuditReport, out_dir, stem: str = "report") -> dict:
    """Write <stem>.md, <stem>.html, <stem>_chart.png and <stem>.json into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    png = chart_png(rep)
    (out / f"{stem}_chart.png").write_bytes(png)
    (out / f"{stem}.md").write_text(to_markdown(rep, f"{stem}_chart.png"))
    (out / f"{stem}.html").write_text(to_html(rep, png))
    summary = {
        "verdict": rep.verdict.to_dict(), "model": rep.model, "cutoff": str(rep.cutoff.date()),
        "claimed_return": rep.claimed_return, "adjusted_return": rep.adjusted_return,
        "original": rep.original.to_dict(), "blindfolded": rep.blind.to_dict(),
        "blindfold_test": rep.blindfold.to_dict(), "cutoff_test": rep.cutoff_result.to_dict(),
        "memory_probe": rep.probe.to_dict() if rep.probe else None, "hygiene": rep.hygiene.to_dict(),
        "settings": rep.settings, "llm_calls": rep.llm_calls, "cache_hits": rep.cache_hits,
    }
    (out / f"{stem}.json").write_text(json.dumps(_clean(summary), indent=2))
    return {k: str(out / f"{stem}.{k}") for k in ("md", "html", "json")}
