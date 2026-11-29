"""A small local web app: upload a CSV or fetch tickers, pick a model, read the report.

    llm-blindfold app            # opens http://127.0.0.1:8750

Standard library only. It binds to localhost by default, keeps every case in
`reports/app/<case id>/`, and never asks for API keys in the browser: keys
come from the environment of the shell that started it.
"""

from __future__ import annotations

import json
import os
import re
import threading
import traceback
import urllib.request
import uuid
import webbrowser
from datetime import datetime
from email.parser import BytesParser
from email.policy import default as email_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from . import __version__
from .data import load_aliases, load_dataset
from .fetch import Fetcher, build_dataset, save
from .llm import LLM, CachedLLM, from_spec
from .pipeline import run_audit, sample_rows
from .report import pct, write_report
from .strategy import LLMSentimentStrategy

MAX_UPLOAD = 50 * 1024 * 1024
CASE_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
SERVED = {"report.html": "text/html; charset=utf-8", "report.md": "text/markdown; charset=utf-8",
          "report.json": "application/json", "report_chart.png": "image/png",
          "data.csv": "text/csv; charset=utf-8", "data_aliases.json": "application/json"}
TEMPLATE_CSV = ("date,ticker,company,text,fwd_return\n"
                "2023-03-01,ACME,Acme Robotics Inc.,Acme Robotics beats estimates and raises guidance,0.0123\n"
                "2023-03-02,ACME,Acme Robotics Inc.,Acme shares slip after a supplier recall,-0.0081\n")


class _Progress(LLM):
    """Counts every reply (cached or not) so the page can show progress."""

    def __init__(self, inner: CachedLLM, tick):
        self.inner, self.tick, self.name = inner, tick, inner.name

    @property
    def calls(self):
        return self.inner.calls

    @property
    def hits(self):
        return self.inner.hits

    def complete(self, prompt: str) -> str:
        out = self.inner.complete(prompt)
        self.tick()
        return out


class Case:
    def __init__(self, cid: str, folder: Path):
        self.id, self.folder = cid, folder
        self.status, self.log, self.error = "running", [], None
        self.done_calls, self.total_calls = 0, 0
        self.summary: Dict = {}
        self.lock = threading.Lock()

    def say(self, msg: str) -> None:
        with self.lock:
            self.log.append(msg)

    def state(self) -> Dict:
        with self.lock:
            return {"id": self.id, "status": self.status, "log": self.log[-60:], "error": self.error,
                    "done": self.done_calls, "total": self.total_calls, "summary": self.summary}


class App:
    def __init__(self, runs: str = "reports/app"):
        self.runs = Path(runs)
        self.runs.mkdir(parents=True, exist_ok=True)
        self.cache = str(self.runs / ".blindfold_cache.sqlite")
        self.fetcher = Fetcher(cache_dir=str(self.runs / ".fetch_cache"))
        self.cases: Dict[str, Case] = {}

    # ---------------------------------------------------------------- jobs

    def start(self, form: Dict[str, str], files: Dict[str, Tuple[str, bytes]]) -> Case:
        cid = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        case = Case(cid, self.runs / cid)
        case.folder.mkdir(parents=True)
        self.cases[cid] = case
        threading.Thread(target=self._run, args=(case, form, files), daemon=True).start()
        return case

    def _run(self, case: Case, form: Dict[str, str], files: Dict[str, Tuple[str, bytes]]) -> None:
        try:
            cutoff = pd.Timestamp(form.get("cutoff", ""))
            if pd.isna(cutoff):
                raise ValueError("enter the model's training cutoff date")
            source = form.get("source", "upload")
            if source == "fetch":
                tickers = re.split(r"[\s,]+", form.get("tickers", "").upper())
                case.say(f"Fetching {', '.join(t for t in tickers if t)} from {form.get('start')} to {form.get('end')}")
                df, aliases = build_dataset(tickers, form.get("start"), form.get("end"), fetcher=self.fetcher,
                                            progress=case.say)
                save(df, aliases, case.folder / "data.csv")
                described = f"web: {', '.join(sorted(df.ticker.unique()))}"
            else:
                if "data" not in files or not files["data"][1].strip():
                    raise ValueError("choose a CSV file to upload")
                (case.folder / "data.csv").write_bytes(files["data"][1])
                df = pd.read_csv(case.folder / "data.csv")
                aliases = {}
                if "aliases" in files and files["aliases"][1].strip():
                    name, raw = files["aliases"]
                    ext = ".json" if name.lower().endswith(".json") else ".csv"
                    ap = case.folder / f"data_aliases{ext}"
                    ap.write_bytes(raw)
                    aliases = load_aliases(str(ap))
                described = f"upload: {files['data'][0]}"
            df = load_dataset(df)
            c = cutoff
            n_pre, n_post = int((df.date < c).sum()), int((df.date >= c).sum())
            case.say(f"Dataset: {len(df):,} rows, {df.ticker.nunique()} tickers, {df.date.min().date()} to "
                     f"{df.date.max().date()} · {n_pre:,} before the cutoff, {n_post:,} after")
            if n_pre < 30 or n_post < 30:
                raise ValueError(f"need at least 30 rows on each side of the cutoff ({c.date()}); "
                                 f"got {n_pre} before and {n_post} after. Move the cutoff or widen the dates.")

            spec = form.get("model", "mock:honest")
            if spec == "custom":
                spec = form.get("custom_model", "").strip()
            sample = int(form.get("sample") or 400)
            probe = int(form.get("probe_size") or 100)
            max_calls = int(form["max_calls"]) if form.get("max_calls") else None
            inner = from_spec(spec, df=df, cutoff=c)
            cached = CachedLLM(inner, cache_path=self.cache, max_calls=max_calls)

            def tick():
                with case.lock:
                    case.done_calls += 1

            llm = _Progress(cached, tick)
            rows = len(sample_rows(df, c, sample))
            case.total_calls = 2 * rows + probe
            case.say(f"Model {inner.name}: scoring {rows:,} headlines twice (as written, then blindfolded) "
                     f"and asking {probe} memory questions")
            rep = run_audit(df, LLMSentimentStrategy(llm), c, aliases, sample=sample, probe_size=probe)
            write_report(rep, case.folder, "report")
            summary = {"verdict": rep.verdict.label, "reasons": rep.verdict.reasons, "model": rep.model,
                       "cutoff": str(c.date()), "claimed": pct(rep.claimed_return), "adjusted": pct(rep.adjusted_return),
                       "rows": rows, "source": described, "new_calls": cached.calls, "cached": cached.hits,
                       "created": case.id[:15]}
            (case.folder / "case.json").write_text(json.dumps(summary, indent=2))
            with case.lock:
                case.summary, case.status = summary, "done"
            case.say(f"Verdict: {rep.verdict.label}. {cached.calls} new model calls, {cached.hits} from cache.")
        except Exception as e:  # report every failure on the page instead of killing the thread
            msg = str(e) or e.__class__.__name__
            if not isinstance(e, (ValueError, RuntimeError, OSError)):
                traceback.print_exc()
            with case.lock:
                case.status, case.error = "error", msg
            case.say(f"Stopped: {msg}")

    def history(self, limit: int = 25):
        out = []
        for d in sorted(self.runs.iterdir(), reverse=True):
            f = d / "case.json"
            if d.is_dir() and CASE_RE.match(d.name) and f.exists():
                try:
                    out.append({"id": d.name, **json.loads(f.read_text())})
                except ValueError:
                    continue
            if len(out) >= limit:
                break
        return out

    def environment(self) -> Dict:
        ollama = []
        try:
            with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=0.6) as r:
                ollama = [m["name"] for m in json.loads(r.read()).get("models", [])]
        except Exception:
            pass
        return {"anthropic_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
                "openai_key": bool(os.environ.get("OPENAI_API_KEY")), "ollama": ollama, "version": __version__}


def parse_multipart(content_type: str, body: bytes) -> Tuple[Dict[str, str], Dict[str, Tuple[str, bytes]]]:
    msg = BytesParser(policy=email_policy).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body)
    form, files = {}, {}
    if not msg.is_multipart():
        raise ValueError("expected a multipart form")
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if filename is not None:
            files[name] = (Path(filename).name, payload)
        else:
            form[name] = payload.decode("utf-8", "replace")
    return form, files


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "llm-blindfold"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: Optional[Dict[str, str]] = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if path == "/api/env":
                return self._json(app.environment())
            if path == "/api/cases":
                return self._json(app.history())
            if path == "/template.csv":
                return self._send(200, TEMPLATE_CSV.encode(), "text/csv",
                                  {"Content-Disposition": 'attachment; filename="blindfold_template.csv"'})
            m = re.match(r"^/api/case/([0-9a-f-]+)$", path)
            if m:
                case = app.cases.get(m.group(1))
                return self._json(case.state()) if case else self._json({"error": "unknown case"}, 404)
            m = re.match(r"^/cases/([0-9a-f-]+)/([a-z_.]+)$", path)
            if m and CASE_RE.match(m.group(1)) and m.group(2) in SERVED:
                f = app.runs / m.group(1) / m.group(2)
                if f.exists():
                    extra = {"Content-Disposition": f'attachment; filename="{m.group(1)}_{m.group(2)}"'} \
                        if m.group(2).endswith((".csv", ".json", ".md")) else None
                    return self._send(200, f.read_bytes(), SERVED[m.group(2)], extra)
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/run":
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_UPLOAD:
                return self._json({"error": "upload is empty or larger than 50 MB"}, 413)
            try:
                form, files = parse_multipart(self.headers.get("Content-Type", ""), self.rfile.read(n))
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            case = app.start(form, files)
            self._json({"id": case.id})

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8750, runs: str = "reports/app", open_browser: bool = True) -> None:
    app = App(runs)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{httpd.server_address[1]}"
    print(f"llm-blindfold app running at {url}  (cases saved in {app.runs}/). Ctrl+C to stop.")
    if host not in ("127.0.0.1", "localhost"):
        print("warning: listening beyond this machine. Anyone who can reach it can run audits on your API keys.")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        httpd.server_close()


PAGE = Path(__file__).with_name("app.html").read_text(encoding="utf-8")
