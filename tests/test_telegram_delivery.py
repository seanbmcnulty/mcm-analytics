"""Telegram delivery diagnostics, duplicate-safe retries and failure counts."""
from __future__ import annotations

import importlib.util
import io
import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests
import urllib3
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lib import telegram as tg


def png(w=12, h=8):
    b = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(b, format="PNG")
    return b.getvalue()


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self.body = body or {"ok": status == 200}
        self.text = str(self.body)

    def json(self):
        return self.body


class FakeSession:
    def __init__(self, outcomes=None):
        self.outcomes = list(outcomes or [])
        self.calls = []

    def post(self, url, **kw):
        files = kw.get("files") or {}
        saved = {k: (v[0], v[1].read(), v[2]) for k, v in files.items()}
        self.calls.append({"url": url, **kw, "files": saved})
        out = self.outcomes.pop(0) if self.outcomes else Resp()
        if isinstance(out, BaseException):
            raise out
        return out


@pytest.fixture
def fake(monkeypatch):
    f = FakeSession()
    monkeypatch.setattr(tg, "credentials", lambda: ("123:SECRET_TEST_TOKEN", "test-chat"))
    monkeypatch.setattr(tg, "_telegram_session", lambda: f)
    monkeypatch.setattr(tg, "_throttle", lambda: None)
    monkeypatch.setattr(tg.time, "sleep", lambda _: None)
    tg.clear_send_error()
    return f


def runner():
    spec = importlib.util.spec_from_file_location("runner_delivery_test", ROOT / "tools" / "run_telegram_blast.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dns_error():
    inner = urllib3.exceptions.NewConnectionError(None, "dns failed")
    return requests.exceptions.ConnectionError(urllib3.exceptions.MaxRetryError(None, "/bot123:SECRET_TEST_TOKEN/sendPhoto", inner))


def test_normal_chart_is_sent_as_photo_with_separate_timeouts(fake):
    data = png()
    assert tg.send_photo(data, "<b>BTC chart</b>")
    assert len(fake.calls) == 1
    c = fake.calls[0]
    assert c["url"].endswith("/sendPhoto")
    assert c["files"]["photo"][1] == data
    connect, read = c["timeout"]
    assert connect >= 30 and read >= 60
    assert tg._photo_timeout(5_000_000)[1] > read


@pytest.mark.parametrize("data", [
    png(210, 10),
    png(5100, 4901),
    b"x" * 10_000_001,
], ids=["aspect-ratio", "dimensions", "bytes"])
def test_images_outside_photo_limits_are_sent_once_as_documents(fake, data):
    assert tg.send_photo(data, "chart")
    assert len(fake.calls) == 1
    assert fake.calls[0]["url"].endswith("/sendDocument")
    assert set(fake.calls[0]["files"]) == {"document"}


def test_over_document_limit_is_not_sent(fake, monkeypatch):
    monkeypatch.setattr(tg, "_DOCUMENT_MAX_BYTES", 10)
    assert not tg.send_photo(png(), "chart")
    assert fake.calls == []


@pytest.mark.parametrize("error", [
    requests.exceptions.ConnectTimeout("connect"),
    dns_error(),
])
def test_pre_upload_connection_failure_retries_with_full_image(fake, error):
    data = png()
    fake.outcomes = [error, Resp()]
    assert tg.send_photo(data, "chart")
    assert len(fake.calls) == 2
    assert [c["files"]["photo"][1] for c in fake.calls] == [data, data]


def test_connection_retries_are_bounded(fake):
    fake.outcomes = [requests.exceptions.ConnectTimeout("x")] * 5
    assert not tg.send_photo(png(), "chart")
    assert len(fake.calls) == 3


@pytest.mark.parametrize("error", [
    requests.exceptions.ReadTimeout("https://api.telegram.org/bot123:SECRET_TEST_TOKEN/sendPhoto"),
    requests.exceptions.ConnectionError("connection reset"),
    requests.exceptions.SSLError("tls"),
    requests.exceptions.ProxyError("proxy"),
    requests.exceptions.ChunkedEncodingError("response"),
])
def test_ambiguous_failures_are_never_retried_and_do_not_leak_token(fake, capsys, error):
    fake.outcomes = [error, Resp()]
    assert not tg.send_photo(png(), "<b>BTC waterfall</b>")
    assert len(fake.calls) == 1
    out = capsys.readouterr().out
    assert type(error).__name__ in out
    assert "delivery unknown" in out
    assert "12x8" in out and "BTC waterfall" in out
    assert "SECRET_TEST_TOKEN" not in out
    assert type(error).__name__ in tg.last_send_error()


def test_rate_limit_and_caption_fallback_still_work(fake):
    fake.outcomes = [
        Resp(429, {"parameters": {"retry_after": 0}}),
        Resp(400, {"description": "can't parse entities"}),
        Resp(),
    ]
    data = png()
    assert tg.send_photo(data, "chart")
    assert len(fake.calls) == 3
    assert "parse_mode" not in fake.calls[2]["data"]
    assert all(c["files"]["photo"][1] == data for c in fake.calls)


@pytest.fixture
def local_telegram(monkeypatch):
    state = {"connections": 0, "requests": [], "mode": "ok"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            state["connections"] += 1

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            state["requests"].append(self.rfile.read(n))
            if state["mode"] == "drop":
                self.close_connection = True
                return
            if state["mode"] == "slow":
                state["release"].wait(2)
                self.close_connection = True
                return
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    state["release"] = threading.Event()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    session = requests.Session()
    session.trust_env = False
    state["session"] = session
    state["base"] = f"http://127.0.0.1:{server.server_port}"

    class Redirect:
        def post(self, url, **kw):
            method = url.rsplit("/", 1)[1]
            return session.post(state["base"] + "/" + method, **kw)

    monkeypatch.setattr(tg, "credentials", lambda: ("123:SECRET_TEST_TOKEN", "test-chat"))
    monkeypatch.setattr(tg, "_telegram_session", lambda: Redirect())
    monkeypatch.setattr(tg, "_throttle", lambda: None)
    try:
        yield state
    finally:
        state["release"].set()
        session.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_local_server_reuses_connection_across_telegram_sends(local_telegram):
    assert tg.send_photo(png(), "one")
    assert tg.send_photo(png(), "two")
    assert tg.send_message("three")
    assert len(local_telegram["requests"]) == 3
    assert local_telegram["connections"] == 1


@pytest.mark.parametrize("mode", ["drop", "slow"])
def test_local_server_failure_after_receiving_upload_is_not_retried(local_telegram, monkeypatch, mode):
    local_telegram["mode"] = mode
    monkeypatch.setattr(tg, "_photo_timeout", lambda size: (1, 0.2))
    assert not tg.send_photo(png(), "chart")
    assert len(local_telegram["requests"]) == 1
    assert "delivery unknown" in tg.last_send_error()


def test_real_connection_refused_is_classified_as_before_upload(monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    session = requests.Session()
    session.trust_env = False
    try:
        with pytest.raises(requests.exceptions.ConnectionError) as exc:
            session.post(f"http://127.0.0.1:{port}/", data=b"x", timeout=1)
        assert tg._failed_before_upload(exc.value)
    finally:
        session.close()


def test_telegram_session_is_shared(monkeypatch):
    monkeypatch.setattr(tg, "_session", None)
    first = tg._telegram_session()
    try:
        assert tg._telegram_session() is first
        assert first.get_adapter("https://api.telegram.org").max_retries.total == 0
    finally:
        first.close()


def failed(caption, step="mcm", kind="photo"):
    return {"kind": kind, "caption": caption, "ok": False, "step": step}


def test_chart_failure_reported_by_page_and_recorder_counts_once():
    r = runner()
    log = [{"step": "mcm", "sent": 0, "failed": [
        "BTC /forward_vol_steepness chart 1/1: failed to **send**"]}]
    calls = [failed("BTC ATM Vega Carry Waterfall\nAssumes static curve shape")]
    assert r.collect_failures(log, calls) == [
        "BTC /forward_vol_steepness chart 1/1: failed to **send** — BTC ATM Vega Carry Waterfall"]


def test_distinct_failures_remain_distinct():
    r = runner()
    log = [
        {"step": "mcm", "sent": 0, "failed": [
            "BTC /a chart 1/2: failed to **render**",
            "BTC /a: table image failed to **send**",
            "BTC /a chart 2/2: failed to **send**",
            "ETH /b chart 1/1: failed to **send**",
        ]},
        {"step": "spot_vol", "sent": 0, "failed": [
            "BTC - CVOL vs Spot",
            "BTC - summary message",
        ]},
    ]
    calls = [
        failed("BTC /a"),
        failed("Same title"),
        failed("Same title"),
        failed("BTC - CVOL vs Spot", "spot_vol"),
        failed("Spot Vol Correlation summary", "spot_vol", "message"),
        failed("Recorder only", "spot_vol"),
    ]
    # Two identical chart captions are two separate failed uploads.
    out = r.collect_failures(log, calls)
    assert len(out) == 7
    assert "BTC /a: table image failed to **send**" in out
    assert "BTC /a chart 1/2: failed to **render**" in out
    assert "Recorder only" in out
    assert sum("Same title" in x for x in out) == 2


@pytest.mark.parametrize("step, label, caption", [
    ("mcm", "BTC /forward_vol_steepness_25d_call chart 1/1: failed to **send**",
     "<b>BTC 25d Call Vega Carry Waterfall</b>"),
    ("spot_vol", "BTC - CVOL vs Spot", "BTC - CVOL vs Spot"),
])
def test_live_runner_summary_with_mocked_telegram(fake, monkeypatch, tmp_path, capsys, step, label, caption):
    r = runner()
    fake.outcomes = [requests.exceptions.ReadTimeout("after upload")]
    monkeypatch.setattr(r, "load_credentials", lambda: ("fake-token", "fake-chat", "test"))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "fake-chat")

    def plan(stages, assets, recorder):
        recorder.current_step = step
        assert not tg.send_photo(png(), caption)
        assert tg.send_photo(png(), "next chart")
        return {"log": [{"step": step, "title": step, "sent": 1, "failed": [label]}], "errors": []}

    monkeypatch.setattr(r, "run_plan", plan)
    code = r.main(["--state-dir", str(tmp_path)])
    out = capsys.readouterr().out
    summary = json.loads(out[out.index("{\n"):])
    assert code == 1
    assert summary["sent"] == 1
    assert summary["failed"] == 1
    assert len(summary["failed_charts"]) == 1
    assert len(fake.calls) == 2  # the timed-out chart was not resent
    assert summary["send_errors"][0]["step"] == step
    assert "ReadTimeout" in summary["send_errors"][0]["error"]
