# Contributing

## Setting up

Create a virtual environment, install the package with its dev extras, and run the tests:

```
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## The one rule that matters

The demo has to keep telling two things apart. Run `llm-blindfold demo` and check the output:

- the honest control should report **Clean**
- the memorizer should report **Likely memorization**

If a change breaks that separation, fix the method. Do not tune thresholds until the output looks right, and do not change the synthetic data so the detector happens to pass. Either one makes the demo pass while the tool stops measuring anything. If you are not sure why the separation moved, say so in the PR and we can look at it together.

## Adding a provider

Providers live in `llm_blindfold/llm.py`. To add one:

1. Subclass `LLM`.
2. Set a `name` class attribute.
3. Implement `complete(prompt) -> str`.
4. Register it in `from_spec` so it can be selected from the command line.

Use only the standard library (`urllib`) for HTTP. Do not add an SDK as a dependency, even if the provider has an official one.

## Adding an audit

Audits return a dataclass with two fields you need to fill in:

- `status`: one of `pass`, `warn`, or `fail`
- `finding`: a plain-English sentence a reader can understand without knowing the code

Wire the new audit into `verdict()` in `audits.py` and make sure it shows up in the report.

## Scope

This project does not place trades, connect to brokers, or give investment advice. Pull requests that add any of those will be closed.

## Dependencies

Keep the runtime dependencies to numpy, pandas, scipy, and matplotlib. Ask before adding anything else.

## Pull requests

- Include a test with every change. A bug fix should come with a test that fails without the fix.
- Keep the test suite under a minute. If a new test is slow, shrink its inputs or mark it so it can be skipped.
- Keep the PR focused on one change.
