# Look-ahead audit: Likely memorization

Model `mock:memorizer@2023-01-01` · training cutoff **2023-01-01** · 2605 rows over 755 dates · llm-blindfold 0.1.0

**Claimed annual return +263.0% → after removing leakage +22.4%**

- Blindfold test: performance depends on seeing names and dates before the cutoff (leakage +0.669 IC, p < 0.001).
- Memory probe: 92% direct-recall accuracy before the cutoff vs 49% after.
- Cutoff test: IC drops +0.707 after the training cutoff (p < 0.001).

![Cumulative returns, original vs blindfolded](memorizer_chart.png)

## Scorecard

| | Original | Blindfolded |
|---|---:|---:|
| Information coefficient | 0.534 | 0.039 |
| Hit rate | 83.7% | 52.2% |
| Annual return | +263.0% | +22.4% |
| Sharpe | 12.21 | 0.97 |
| Sharpe after 10 bps costs | 10.10 | -0.95 |
| Deflated Sharpe (1 trial) | 1.00 | 0.95 |

## Audits

### Blindfold test: Flag

Hiding names and dates costs the strategy +0.669 IC before the cutoff but +0.000 after it. The difference, +0.669 IC (95% CI +0.619 to +0.712, p < 0.001), is performance that only exists when the model can see who and when, in the period it was trained on. That is the signature of memorized outcomes.

| | IC original | IC blindfolded | Gap | 95% CI |
|---|---:|---:|---:|---|
| Before cutoff | 0.720 | 0.051 | +0.669 | +0.619 to +0.712 |
| After cutoff | 0.013 | 0.013 | +0.000 | +0.000 to +0.000 |
| **Leakage (diff-in-diff)** | | | **+0.669** | +0.619 to +0.712, p < 0.001 |

### Cutoff test: Flag

IC falls from 0.720 before the cutoff to 0.013 after it (drop +0.707, p < 0.001); Sharpe goes from 27.44 to 0.45. The edge mostly lives in the period the model could have read about. Markets after the cutoff are a different regime, so a drop alone does not prove memorization.

### Memory probe: Flag

Asked point-blank, the model calls the direction right 92% of the time before the cutoff (n=100, p < 0.001 vs a coin flip) and 49% after it (n=100). No headline, no analysis: it is answering from memory.

### Hygiene: Pass

- Survivorship: 5 of 30 tickers stop appearing before the end of the sample, so the universe does not look survivor-only.
- Costs: The strategy survives costs up to about 57 bps; at 10 bps its Sharpe is 10.10.
- Deflated Sharpe: Deflated Sharpe is 1.00 given 1 trial(s), so the Sharpe ratio is unlikely to be luck alone.

---

Research and evaluation output only. llm-blindfold does not trade, connect to brokers or give investment advice. A clean result means these tests found no memorization; it does not mean a strategy will make money.
