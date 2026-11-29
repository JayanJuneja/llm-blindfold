import json

import numpy as np
import pandas as pd
import pytest

from llm_blindfold import (Anonymizer, CachedLLM, FunctionStrategy, LLMSentimentStrategy, MockHonestLLM,
                           MockMemorizerLLM, BudgetExceeded, deflated_sharpe, information_coefficient,
                           mask_dates, parse_signal, run_audit, scan_residual)
from llm_blindfold.audits import CLEAN, LIKELY, memory_probe
from llm_blindfold.cli import main
from llm_blindfold.llm import LLM, from_spec
from llm_blindfold.metrics import scorecard
from llm_blindfold.synthetic import make_dataset

CUT = "2023-01-01"


@pytest.fixture(scope="module")
def market():
    return make_dataset()


@pytest.fixture(scope="module")
def honest(market):
    df, al = market
    return run_audit(df, LLMSentimentStrategy(MockHonestLLM()), CUT, al, n_boot=300)


@pytest.fixture(scope="module")
def memorizer(market):
    df, al = market
    return run_audit(df, LLMSentimentStrategy(MockMemorizerLLM(df, CUT)), CUT, al, n_boot=300)


# ------------------------------------------------------------- anonymizer

def test_anonymizer_replaces_every_identifier():
    a = Anonymizer({"HLVR": "Halvorsen Robotics Inc.", "MRSK": "Marsk Semiconductor"},
                   {"HLVR": ["the Oslo-based robot maker"]})
    out = a.text("Halvorsen Robotics (HLVR) and $MRSK rallied; the Oslo-based robot maker beat "
                 "on March 4, 2022, ahead of Marsk Semiconductor's Q3 2022 report. NASDAQ:HLVR, Halvorsen.")
    for ident in ("Halvorsen", "HLVR", "MRSK", "Marsk", "Oslo", "2022", "March"):
        assert ident not in out, (ident, out)
    assert "Company" in out and "[DATE]" in out and "[PERIOD]" in out
    assert scan_residual([out], a) == []


def test_anonymizer_ids_are_stable_and_distinct():
    a = Anonymizer({"AAA": "Alpha Corp", "BBB": "Beta Corp"})
    assert a.company_label("AAA") != a.company_label("BBB")
    assert a.text("Alpha Corp") == a.text("alpha corp")


def test_residual_scan_catches_misses():
    a = Anonymizer({"HLVR": "Halvorsen Robotics"})
    # The anonymizer does not know this alias, so it survives and the scan must flag the ticker it can still see.
    leaks = scan_residual(["Company 1 rose, HLVR said", "nothing here", "results for 2021"], a)
    assert {l.row for l in leaks} == {0, 2}


def test_date_masking_leaves_ordinary_words():
    assert mask_dates("Sales may rise in May 2022") == "Sales may rise in [MONTH]"
    assert mask_dates("on 2021-03-04 and 4/3/2021") == "on [DATE] and [DATE]"


def test_synthetic_set_has_no_residual_leaks(market):
    df, al = market
    a = Anonymizer.from_frame(df, al)
    assert scan_residual(a.frame(df)["text"], a) == []


# ------------------------------------------------------------- parsing and metrics

@pytest.mark.parametrize("reply,expected", [
    ("0.4", 0.4), ("+0.25", 0.25), ("-.3", -0.3), ("Score: −0.6", -0.6), ("7/10", 0.4),
    ("2", 1.0), ("positive", 0.5), ("I cannot tell", None),
])
def test_parse_signal(reply, expected):
    got = parse_signal(reply)
    assert got == pytest.approx(expected) if expected is not None else got is None


def test_perfect_signal_has_ic_one():
    r = np.random.default_rng(0).normal(size=500)
    assert information_coefficient(r, r) == pytest.approx(1.0)
    assert information_coefficient(-r, r) == pytest.approx(-1.0)


def test_deflated_sharpe_is_a_probability():
    rng = np.random.default_rng(1)
    for mu in (-0.002, 0.0, 0.001, 0.01):
        for n in (1, 10, 1000):
            d = deflated_sharpe(rng.normal(mu, 0.01, 500), n)
            assert 0.0 <= d <= 1.0
    good = rng.normal(0.002, 0.01, 750)
    assert deflated_sharpe(good, 1) > deflated_sharpe(good, 1000)


def test_scorecard_basics():
    df = pd.DataFrame({"date": pd.to_datetime(["2022-01-03"] * 2 + ["2022-01-04"] * 2),
                       "ticker": ["A", "B", "A", "B"], "fwd_return": [0.01, -0.01, 0.02, -0.02]})
    sc = scorecard(df, [1, -1, 1, -1])
    assert sc.hit_rate == 1.0 and sc.ann_return > 0


# ------------------------------------------------------------- cache and budget

class Counter(LLM):
    name = "counter"

    def __init__(self):
        self.n = 0

    def complete(self, prompt):
        self.n += 1
        return "0.1"


def test_cache_prevents_repeat_calls(tmp_path):
    inner = Counter()
    llm = CachedLLM(inner, cache_path=str(tmp_path / "c.sqlite"))
    for _ in range(3):
        llm.complete("same prompt")
    assert inner.n == 1 and llm.hits == 2
    again = CachedLLM(inner, cache_path=str(tmp_path / "c.sqlite"))
    again.complete("same prompt")
    assert inner.n == 1  # survives a restart


def test_budget_caps_uncached_calls(tmp_path):
    llm = CachedLLM(Counter(), cache_path=None, max_calls=2)
    llm.complete("a"), llm.complete("b"), llm.complete("a")
    with pytest.raises(BudgetExceeded):
        llm.complete("c")


def test_model_specs():
    assert from_spec("openai-compat:http://localhost:11434/v1:llama3.1:8b").model == "llama3.1:8b"
    assert from_spec("openai-compat:http://localhost:11434/v1:llama3.1:8b").base_url == "http://localhost:11434/v1"
    with pytest.raises(ValueError):
        from_spec("nonsense")


# ------------------------------------------------------------- the controls

def test_honest_control_is_clean(honest):
    assert honest.verdict.label == CLEAN
    assert honest.blindfold.status == "pass"
    assert honest.cutoff_result.status != "fail"
    assert honest.probe.status != "fail"


def test_memorizer_is_flagged_by_all_three_audits(memorizer):
    assert memorizer.verdict.label == LIKELY
    assert memorizer.blindfold.status == "fail"
    assert memorizer.cutoff_result.status == "fail"
    assert memorizer.probe.status == "fail"
    assert memorizer.adjusted_return < memorizer.claimed_return / 3


def test_memory_probe_is_chance_after_cutoff(market):
    df, _ = market
    pr = memory_probe(df, MockMemorizerLLM(df, CUT), CUT, n=400)
    assert abs(pr.acc_post - 0.5) < 0.1
    assert pr.acc_pre > 0.8


def test_function_strategy_without_probe(market):
    df, al = market
    rep = run_audit(df, FunctionStrategy(lambda c: 0.5 if "gains" in c.text else 0.0), CUT, al, n_boot=100)
    assert rep.probe is None and rep.verdict.label == CLEAN


def test_strategy_never_sees_returns(market):
    df, al = market
    seen = []
    run_audit(df.head(200), FunctionStrategy(lambda c: seen.append(c) or 0.0), CUT, al, n_boot=20)
    assert all(not hasattr(c, "fwd_return") for c in seen)
    assert all(c.date is None for c in seen if c.masked)


def test_demo_cli_writes_reports(tmp_path):
    assert main(["demo", "--out", str(tmp_path), "--boot", "200"]) == 0
    for stem in ("honest", "memorizer"):
        assert (tmp_path / f"{stem}.html").read_text().startswith("<!doctype html>")
        assert (tmp_path / f"{stem}.md").exists()
    assert json.loads((tmp_path / "memorizer.json").read_text())["verdict"]["label"] == LIKELY


# ------------------------------------------------------------- fetch and app (offline)

RSS = b"""<?xml version="1.0"?><rss><channel>
<item><title>Halvorsen beats estimates - Reuters</title><pubDate>Tue, 03 Jan 2023 08:00:00 GMT</pubDate><source>Reuters</source></item>
<item><title>Halvorsen cuts guidance - Bloomberg</title><pubDate>Fri, 06 Jan 2023 08:00:00 GMT</pubDate><source>Bloomberg</source></item>
<item><title>no date</title></item>
</channel></rss>"""

CHART = {"chart": {"result": [{"meta": {"gmtoffset": -18000, "longName": "Halvorsen Robotics Inc.", "shortName": "Halvorsen"},
                               "timestamp": [1672756200, 1672842600, 1672929000, 1673015400, 1673274600],
                               "indicators": {"adjclose": [{"adjclose": [100.0, 110.0, 99.0, 99.0, 108.9]}]}}]}}


def test_parse_rss_strips_source_and_skips_undated():
    from llm_blindfold.fetch import parse_rss
    items = parse_rss(RSS)
    assert [i["title"] for i in items] == ["Halvorsen beats estimates", "Halvorsen cuts guidance"]
    assert items[0]["date"] == "2023-01-03"


def test_align_trades_the_day_after_publication():
    from llm_blindfold.fetch import align, parse_chart
    prices, info = parse_chart(json.dumps(CHART).encode())
    assert info["name"] == "Halvorsen Robotics Inc." and len(prices) == 5
    heads = [{"date": "2023-01-03"}, {"date": "2023-01-06"}, {"date": "2023-01-09"}]
    out = align(heads, prices, horizon=1, lag=1)
    assert out[0] == ("2023-01-04", pytest.approx(99 / 110 - 1))  # published Tue, traded at Wed close
    assert out[1] is None and out[2] is None  # no price two days later
    same = align(heads[:1], prices, horizon=1, lag=0)
    assert same[0] == ("2023-01-03", pytest.approx(0.10))


def test_bad_tickers_and_missing_prices_are_clear_errors():
    from llm_blindfold.fetch import FetchError, build_dataset, parse_chart
    with pytest.raises(FetchError):
        build_dataset(["not a ticker!"], "2023-01-01", "2023-02-01")
    with pytest.raises(FetchError, match="no prices"):
        parse_chart(b'{"chart":{"result":null,"error":{"description":"No data found"}}}', "ZZZZ")


def test_cli_reports_missing_file_without_traceback(capsys):
    assert main(["audit", "--data", "missing.csv", "--model", "mock:honest", "--cutoff", CUT]) == 2
    assert "file not found: missing.csv" in capsys.readouterr().err


def test_app_runs_an_uploaded_case(tmp_path, market):
    import threading
    import time
    import urllib.request
    from http.server import ThreadingHTTPServer
    from llm_blindfold.app import App, make_handler

    df, _ = market
    app = App(str(tmp_path))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert b"Open a case" in urllib.request.urlopen(base + "/").read()
        b = "----blindfoldtest"
        fields = {"source": "upload", "model": "mock:memorizer", "cutoff": CUT, "sample": "300", "probe_size": "60"}
        body = "".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in fields.items()).encode()
        body += (f'--{b}\r\nContent-Disposition: form-data; name="data"; filename="m.csv"\r\nContent-Type: text/csv\r\n\r\n'.encode()
                 + df.to_csv(index=False).encode() + f"\r\n--{b}--\r\n".encode())
        req = urllib.request.Request(base + "/api/run", data=body, headers={"Content-Type": f"multipart/form-data; boundary={b}"})
        cid = json.loads(urllib.request.urlopen(req).read())["id"]
        for _ in range(240):
            state = json.loads(urllib.request.urlopen(f"{base}/api/case/{cid}").read())
            if state["status"] != "running":
                break
            time.sleep(0.25)
        assert state["status"] == "done", state
        assert state["summary"]["verdict"] == LIKELY
        assert urllib.request.urlopen(f"{base}/cases/{cid}/report.html").read().startswith(b"<!doctype html>")
        assert json.loads(urllib.request.urlopen(base + "/api/cases").read())[0]["id"] == cid
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base}/cases/{cid}/..%2Fsecret")
    finally:
        srv.shutdown()
