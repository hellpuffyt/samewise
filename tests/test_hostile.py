"""Answers and addresses that are broken or hostile. None of them may end in exit code 1, which means a fault."""

import json
import socketserver
import threading
import time

import pytest

from samewise.cli import main

ESCAPE = "\x1b[31mX"


def reply(body):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    return b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(data), data)


def chat(**changes):
    entry = {"token": "A", "bytes": None, "logprob": -1.0} | changes
    listed = [entry | {"token": t} if "token" not in changes else entry for t in "ABCD"]
    return reply(
        {"choices": [{"message": {"content": "A"}, "logprobs": {"content": [entry | {"top_logprobs": listed}]}}]}
    )


BROKEN = {
    "garbage status line": b"\x1b[31mgarbage\r\n\r\n",
    "short body": b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{",
    "deep nesting": reply(b"[" * 200_000),
    "logprob is text": chat(logprob="-1.0"),
    "logprob is true": chat(logprob=False),
    "logprob is an escape": chat(logprob=ESCAPE, token=5),
    "logprob is positive": chat(logprob=3),
    "bytes are text": chat(bytes=["x"], token="\ufffd"),
    "bytes are a number": chat(bytes=5, token="\ufffd"),
    "all impossible": chat(logprob=-9999),
    "minus infinity": chat(logprob=float("-inf")),
    "a list": reply([1]),
    "null": reply(None),
}


@pytest.fixture
def raw():
    servers = []

    def begin(answer):
        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                self.server.seen.append(self.request.recv(65536))
                for part in [answer] if isinstance(answer, bytes) else answer:
                    try:
                        self.request.sendall(part)
                    except OSError:
                        return

        class Quick(socketserver.ThreadingTCPServer):
            daemon_threads = True

        server = Quick(("127.0.0.1", 0), Handler)
        server.seen = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server, f"http://127.0.0.1:{server.server_address[1]}"

    yield begin
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("case", BROKEN)
def test_a_broken_answer_is_no_verdict(raw, capsys, case):
    _, url = raw(BROKEN[case])
    assert main([url, "--model", "x"]) == 2
    out, err = capsys.readouterr()
    assert err.startswith("samewise: ") and "\x1b" not in out + err


@pytest.mark.parametrize("url", ["http://127.0.0.1:abc", "http://a b/", "http://[::1", "http://", ""])
def test_a_mistyped_address_is_no_verdict(capsys, url):
    assert main([url, "--model", "x"]) == 2
    assert capsys.readouterr().err.startswith("samewise: ")


@pytest.mark.parametrize("seconds", ["inf", "nan", "0", "-1", "x"])
def test_a_mistyped_timeout_is_refused(seconds):
    with pytest.raises(SystemExit) as stop:
        main(["http://127.0.0.1:9", "--model", "x", "--timeout", seconds])
    assert stop.value.code == 2


def test_an_error_cannot_control_the_terminal_or_show_the_key(raw, capsys, monkeypatch):
    monkeypatch.setenv("SAMEWISE_API_KEY", "very-secret")
    _, url = raw(b"HTTP/1.1 500 no\r\n\r\nyour key very-secret \x1b[31m is wrong")
    assert main([url, "--model", "x"]) == 2
    err = capsys.readouterr().err
    assert "is wrong" in err and "very-secret" not in err and "\x1b" not in err


def test_a_password_in_the_address_is_refused_and_not_shown(capsys):
    assert main(["http://me:hunter2@127.0.0.1:9", "--model", "x"]) == 2
    assert "hunter2" not in capsys.readouterr().err


def test_a_proxy_is_not_used(raw, monkeypatch):
    proxy, address = raw(BROKEN["null"])
    server, url = raw(BROKEN["null"])
    monkeypatch.setenv("http_proxy", address)
    monkeypatch.delenv("no_proxy", raising=False)
    assert main([url, "--model", "x"]) == 2
    assert server.seen and not proxy.seen


def test_a_slow_drip_ends_at_the_timeout(raw, capsys):
    def drip():
        yield b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n"
        for _ in range(60):
            time.sleep(0.1)
            yield b" "

    _, url = raw(drip())
    begin = time.monotonic()
    assert main([url, "--model", "x", "--timeout", "1"]) == 2
    assert time.monotonic() - begin < 4


def test_a_public_address_needs_a_flag(capsys):
    assert main(["https://8.8.8.8", "--model", "x"]) == 2
    err = capsys.readouterr().err
    assert "--remote" in err and "3622" in err
