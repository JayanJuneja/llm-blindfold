# Look-ahead audit: Clean

Model `mock:honest` · training cutoff **2023-01-01** · 2605 rows over 755 dates · llm-blindfold 0.1.0

**Claimed annual return +22.4% → after removing leakage +22.4%**

- No audit found performance that depends on what the model could remember.

![Cumulative returns, original vs blindfolded](honest_chart.png)

## Scorecard

| | Original | Blindfolded |
|---|---:|---:|
| Information coefficient | 0.039 | 0.039 |
| Hit rate | 52.2% | 52.2% |
| Annual return | +22.4% | +22.4% |
| Sharpe | 0.97 | 0.97 |
| Sharpe after 10 bps costs | -0.95 | -0.95 |
| Deflated Sharpe (1 trial) | 0.95 | 0.95 |

## Audits

### Blindfold test: Pass

Blindfolding changes performance about as much before the cutoff (+0.000 IC) as after (+0.000). No sign that the model needs names and dates to perform.

| | IC original | IC blindfolded | Gap | 95% CI |
|---|---:|---:|---:|---|
| Before cutoff | 0.051 | 0.051 | +0.000 | +0.000 to +0.000 |
| After cutoff | 0.013 | 0.013 | +0.000 | +0.000 to +0.000 |
| **Leakage (diff-in-diff)** | | | **+0.000** | +0.000 to +0.000, p 1.000 |

### Cutoff test: Pass

Performance holds up after the cutoff (IC 0.051 before, 0.013 after; Sharpe 1.25 → 0.45).

### Memory probe: Pass

Asked directly, the model is at coin-flip level: 51% before the cutoff (n=100) and 49% after (n=100).

### Hygiene: Flag

- Survivorship: 5 of 30 tickers stop appearing before the end of the sample, so the universe does not look survivor-only.
- Costs: The edge disappears at 5.0 bps of trading cost, below the assumed 10 bps. After costs the Sharpe is -0.95.
- Deflated Sharpe: Deflated Sharpe is 0.95 given 1 trial(s), so the Sharpe ratio is unlikely to be luck alone.

## Notes

- The edge disappears at 5.0 bps of trading cost, below the assumed 10 bps. After costs the Sharpe is -0.95.

---

Research and evaluation output only. llm-blindfold does not trade, connect to brokers or give investment advice. A clean result means these tests found no memorization; it does not mean a strategy will make money.
