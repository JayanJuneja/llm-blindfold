# llm-blindfold

**Does your LLM trading strategy know the future because it read about it?**

Ask a language model whether a 2021 headline about Nvidia is good news and it may simply remember what Nvidia's stock did next. Backtest that model over its own training window and you get beautiful, meaningless numbers. Li, Wang & Ma (2026) call this *parametric look-ahead bias*: the future is leaking from the model's weights, not your data pipeline.

`llm-blindfold` tests for it. It reruns your strategy with company names and dates masked, compares performance on either side of the model's training cutoff, and asks the model point-blank what happened. Then it writes a report card that tells you how much of the backtest you can believe.

![Demo report for a model that memorizes outcomes](https://raw.githubusercontent.com/JayanJuneja/llm-blindfold/main/docs/report-memorizer.png)

> Research and evaluation only. This tool never places trades, never connects to a broker and does not give investment advice. It tells you whether a backtest can be trusted, nothing more.

## Quickstart

```bash
pip install llm-blindfold        # or: pip install -e . from a clone
llm-blindfold demo
```

The demo builds a fictional market (30 invented companies, three years of headlines with a weak but real tone signal) and audits two mock models that act as controls:

```
  honest control         Clean                    claimed   +22.4%  → leakage-adjusted   +22.4%
  memorizer control      Likely memorization      claimed  +263.0%  → leakage-adjusted   +22.4%

Detector check: passed. Honest control is clean and the memorizer is caught.
```

The honest mock only reads tone words. The memorizer knows every outcome before its fake training cutoff and uses that knowledge whenever it can see a ticker and a date. Once the leakage is removed, the memorizer's 263% shrinks to the honest model's 22.4%, which is the return the headlines can actually support. Reports land in `reports/demo/` as HTML, Markdown and JSON.

### Use the web app

```bash
llm-blindfold app
```

This opens a local page at `http://127.0.0.1:8750`. Upload your own CSV, or type a few tickers and let it collect real headlines and prices. Then pick a model and a training cutoff and press **Run the audit**. Progress and the verdict appear beside the form, the full report opens in a new tab, and every case is kept in `reports/app/` with a list of past cases. The two fake models are free, so you can try the whole flow without an API key.

The app only listens on your own machine. API keys come from the shell that started it and are never typed into the page.

### Fetch real headlines

```bash
llm-blindfold fetch --tickers AAPL,MSFT,NVDA --start 2022-07-01 --end 2023-06-30 --out data/news.csv
```

This writes a ready-to-audit CSV (plus an aliases file) from Google News headlines and Yahoo Finance daily prices. Neither needs a key. Google News only gives the day a story was published, not the time, so each headline is traded at the close of the next trading day. That way a story that came out after the bell can't leak into its own return. Responses are cached in `.blindfold_fetch/`, so a rerun makes no new requests.

Both sources are unofficial. Google's feed is for personal, non-commercial use, and Yahoo's endpoint can change without notice. They're fine for checking a model yourself. For published research or a product, use a licensed news feed and upload it as a CSV.

### Audit a real model

```bash
export ANTHROPIC_API_KEY=...
llm-blindfold audit --data news.csv --model anthropic:claude-haiku-5-5 \
    --cutoff 2025-02-01 --aliases aliases.json --out reports/
```

Free and local with [Ollama](https://ollama.com):

```bash
llm-blindfold audit --data news.csv --model openai-compat:http://localhost:11434/v1:llama3.1:8b \
    --cutoff 2023-12-01 --out reports/
```

Any `/chat/completions` endpoint works (OpenAI, vLLM, LM Studio). Set `OPENAI_API_KEY` if it needs one.

**Keeping the bill small.** Every prompt and reply is cached in `.blindfold_cache.sqlite`, so rerunning an audit costs nothing. `--sample 400` (the default) scores 400 rows, half on each side of the cutoff. `--probe-size 100` sets how many direct questions to ask. `--max-calls N` is a hard stop on new API calls. A default audit makes at most 2 × 400 + 100 = 900 short calls.

### Data format

A CSV with one row per piece of text:

| column | meaning |
|---|---|
| `date` | the day the text was available, `YYYY-MM-DD` |
| `ticker` | e.g. `NVDA` |
| `company` | e.g. `NVIDIA Corporation` |
| `text` | headline, news snippet or any context you give the model |
| `fwd_return` | realized return after `date`. Used for scoring only. The strategy never sees it. |

Aliases are optional but matter a lot. Pass `{"NVDA": ["Nvidia", "the Santa Clara chipmaker"]}` as JSON, or a CSV with `ticker,alias`. See [examples/aliases.json](https://github.com/JayanJuneja/llm-blindfold/blob/main/examples/aliases.json).

## How the audits work

### 1. Blindfold test

Every ticker (`NVDA`, `$NVDA`, `(NASDAQ: NVDA)`), company name, short name and alias is replaced with a neutral ID such as `Company 17`. Explicit dates, months, quarters, years and weekdays are masked. The date line is withheld from the prompt. Then the strategy runs again.

Glasserman & Lin (2023) point out that the gap between original and anonymized performance has two parts. One is look-ahead bias. The other is a *distraction effect*: a famous name can help or hurt a model's reading for reasons that have nothing to do with memory. Before the training cutoff you see both. After it there is nothing to remember, so you see distraction only. The leakage estimate is the difference of the two:

```
leakage ≈ (IC original − IC blindfolded) before cutoff
        − (IC original − IC blindfolded) after cutoff
```

Confidence intervals and p-values come from a bootstrap that resamples whole dates, so headlines that share a market day stay together. Both arms use the same resampled dates.

After anonymizing, a residual scan looks for any known identifier or year that survived. If it finds one, the report says so and lists it, because a blindfold with holes understates leakage.

### 2. Cutoff test

Performance on the original data before vs after the training cutoff, with a bootstrap test on the drop in IC. This is supporting evidence only. The world after a cutoff is a different market, and a strategy can stop working for honest reasons.

### 3. Memory probe

On a sample of rows the model is asked: *"Did {company} ({ticker}) stock go up or down in the next trading day after {date}?"* No headline, no context. A model without memory should be right half the time. Accuracy is checked against 50% with a binomial test, separately before and after the cutoff, plus a Fisher test that the pre-cutoff accuracy is higher.

### 4. Hygiene

- **Survivorship.** If no ticker ever drops out of the sample, the universe was probably built from today's constituents.
- **Costs.** Sharpe at 0, 5, 10, 25 and 50 bps per unit of turnover, and the break-even cost.
- **Deflated Sharpe** (Bailey & López de Prado, 2014). Pass `--trials` with the number of variants you tried, honestly counted.

### Verdict

The blindfold test and the memory probe are direct evidence. The cutoff test supports them.

| evidence | verdict |
|---|---|
| both direct tests, or one direct test plus the cutoff test | **Likely memorization** |
| one direct test, or the cutoff test alone | **Some leakage suspected** |
| nothing | **Clean** |

A test flags at p < 0.01 and needs at least 0.02 of IC effect, so a huge sample can't turn a trivial gap into a finding. With three tests at 1% each, an honest model is rarely flagged by chance. Across eight random synthetic markets the honest control passed every audit and the memorizer failed every audit.

## Using it from Python

```python
from llm_blindfold import CachedLLM, AnthropicLLM, LLMSentimentStrategy, run_audit
from llm_blindfold.report import write_report

llm = CachedLLM(AnthropicLLM("claude-haiku-5-5"), max_calls=1000)
rep = run_audit("news.csv", LLMSentimentStrategy(llm), cutoff="2025-02-01",
                aliases={"NVDA": ["Nvidia"]}, sample=400)
print(rep.verdict.label, rep.verdict.reasons)
write_report(rep, "reports/")
```

### Wrapping your own strategy

Anything that maps a context to a number in [-1, 1] works:

```python
from llm_blindfold import FunctionStrategy

def my_signal(ctx):            # ctx.date, ctx.ticker, ctx.company, ctx.text, ctx.masked
    decision = my_agents.analyze(headline=ctx.text, as_of=ctx.date)
    return {"BUY": 1.0, "HOLD": 0.0, "SELL": -1.0}[decision]

rep = run_audit("news.csv", FunctionStrategy(my_signal), "2025-02-01", probe_llm=my_llm)
```

Frameworks such as TradingAgents fetch their own news and prices by ticker. Blindfolding the input text does nothing there, because the agents would just look the company up again. To get the full blindfold test you need a text-in, signal-out hook: a way to hand the framework the text yourself and turn off its own lookups. Without that you can still run the cutoff test and the memory probe against the underlying model.

## Limitations

- **Masking is never perfect.** "The Cupertino iPhone maker" names Apple without saying Apple. Unusual events such as a famous bankruptcy or a CEO's name give the game away too. Add aliases, read the residual-leak list and the sample table in the report, and treat a clean blindfold result as a lower bound on leakage.
- **Regimes differ across the cutoff.** The diff-in-diff handles the distraction effect, but if the market itself changes at the cutoff, the after-cutoff baseline moves with it.
- **Cutoffs are fuzzy.** Vendors publish approximate training cutoffs, and models often know less about the last few months before them. Try a cutoff a few months earlier as a robustness check.
- **Small samples are noisy.** A few hundred rows after the cutoff gives wide intervals. The report prints them, so read them.
- **The probe measures recall, not use.** A model can remember an outcome and still not use it when scoring a headline, or the reverse.

## Related work and credits

- Glasserman, P. & Lin, C. (2023). *Assessing Look-Ahead Bias in Stock Return Predictions Generated By GPT Sentiment Analysis.* [arXiv:2309.17322](https://arxiv.org/abs/2309.17322). The anonymization method and the distraction effect come from here.
- Gao, Jiang & Yan. *Detecting Lookahead Bias in LLM Forecasts.* [arXiv:2512.23847](https://arxiv.org/abs/2512.23847).
- Li, Wang & Ma (2026). *Mitigating Look-Ahead Bias in Financial Backtesting with LLMs.* [arXiv:2605.24564](https://arxiv.org/abs/2605.24564). Coins *parametric look-ahead bias*.
- Bailey, D. H. & López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality.* Journal of Portfolio Management.

**Complementary tools.** [leakguard-mcp](https://github.com/search?q=leakguard-mcp) and [backtest-auditor](https://github.com/search?q=backtest-auditor) lint strategy *code* for data leakage, such as a `shift(-1)` in the wrong place or a fit on the full sample. `llm-blindfold` tests the *model's memory* at runtime. Clean code can still sit on a model that remembers the answers, so use both.

## Roadmap

- Paraphrase-based blindfolding: have a second model rewrite the text so that distinctive wording can't identify the company.
- Cutoff sweep: estimate the effective cutoff by scanning where recall accuracy falls to 50%.
- Per-company leakage, to show which names the model remembers best.
- Multi-day horizons with overlapping-return corrections.
- Batch APIs for cheaper large audits.
- More news sources for `fetch` (SEC 8-K filings, licensed feeds).
- A small benchmark of real headlines with permissive licensing.

## Contributing

See [CONTRIBUTING.md](https://github.com/JayanJuneja/llm-blindfold/blob/main/CONTRIBUTING.md). The one rule: the demo controls must keep separating. If a change makes the honest model look guilty or lets the memorizer go free, fix the method. Don't tune the numbers.

MIT licensed. © 2026 Jayan Juneja.
