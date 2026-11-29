"""llm-blindfold: audit LLM trading and forecasting backtests for look-ahead bias.

Research and evaluation only. Nothing here trades, connects to a broker or
gives investment advice.
"""

__version__ = "0.2.0"

from .anonymize import Anonymizer, mask_dates, scan_residual
from .audits import blindfold_test, cutoff_test, hygiene_checks, memory_probe, verdict
from .data import Context, load_aliases, load_dataset
from .llm import AnthropicLLM, BudgetExceeded, CachedLLM, MockHonestLLM, MockMemorizerLLM, OpenAICompatLLM, from_spec
from .metrics import deflated_sharpe, information_coefficient, scorecard
from .pipeline import AuditReport, run_audit
from .strategy import FunctionStrategy, LLMSentimentStrategy, Strategy, parse_signal

__all__ = [
    "Anonymizer", "mask_dates", "scan_residual", "blindfold_test", "cutoff_test", "hygiene_checks",
    "memory_probe", "verdict", "Context", "load_aliases", "load_dataset", "AnthropicLLM", "BudgetExceeded",
    "CachedLLM", "MockHonestLLM", "MockMemorizerLLM", "OpenAICompatLLM", "from_spec", "deflated_sharpe",
    "information_coefficient", "scorecard", "AuditReport", "run_audit", "FunctionStrategy",
    "LLMSentimentStrategy", "Strategy", "parse_signal",
]
