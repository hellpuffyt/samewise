"""Answers and addresses that are broken or hostile. None of them may end in exit code 1, which means a fault."""

import json
import socketserver
import threading
import time

import pytest

from samewise.cli import explain, main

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


KEY = "sk-SECRET\\KEY-0123456789"
LEAKS = {
    "status line": b"garbage " + KEY.encode() + b"\r\n\r\n",
    "body": b"HTTP/1.1 500 no\r\n\r\nyour key " + KEY.encode(),
    "body, at the cut": b"HTTP/1.1 500 no\r\n\r\n" + b"x" * 285 + KEY.encode(),
}


@pytest.mark.parametrize("case", LEAKS)
def test_the_key_is_never_printed_in_an_error(raw, capsys, monkeypatch, case):
    monkeypatch.setenv("SAMEWISE_API_KEY", KEY)
    _, url = raw(LEAKS[case])
    assert main([url, "--model", "x"]) == 2
    out, err = capsys.readouterr()
    assert "SECRET" not in out + err and "sk-" not in out + err


@pytest.mark.parametrize("option", [[], ["--json"]])
def test_a_key_sent_back_as_the_model_name_is_not_printed(monkeypatch, capsys, option):
    monkeypatch.setenv("SAMEWISE_API_KEY", KEY)
    monkeypatch.setattr("samewise.cli.Server", lambda *_: None)
    result = {"model": KEY, "url": "u", "prompt": "p", "requests": 1, "checks": []}
    monkeypatch.setattr("samewise.cli.run", lambda *_: result)
    main(["http://127.0.0.1:9", *option])
    out = capsys.readouterr().out
    assert "***" in out and "SECRET" not in out


@pytest.mark.parametrize("always", [None, json.dumps(KEY)])
def test_a_key_sent_back_as_a_token_is_hidden_before_it_is_cut(monkeypatch, always):
    monkeypatch.setenv("SAMEWISE_API_KEY", KEY)
    tokens = [{"token": json.dumps(KEY), "expected": 0.5, "drawn": 1.0}]
    check = {"check": "temperature=1", "verdict": "WRONG", "draws": 300, "ruled_out": 0, "seeds": ""}
    line, rows = explain(check | {"tokens": tokens, "always": always})
    assert "sk-" not in line + "".join(rows)
    assert "***" in line + "".join(rows)


def test_a_line_break_after_the_key_is_dropped(raw, monkeypatch):
    server, url = raw(BROKEN["null"])
    monkeypatch.setenv("SAMEWISE_API_KEY", KEY + "\n")
    assert main([url, "--model", "x"]) == 2
    assert f"Bearer {KEY}\r\n".encode() in server.seen[0]


@pytest.mark.parametrize("inside", ["\n", "\x1b", "\u20ac"])
def test_a_key_that_cannot_be_sent_is_refused_and_not_printed(raw, capsys, monkeypatch, inside):
    server, url = raw(BROKEN["null"])
    monkeypatch.setenv("SAMEWISE_API_KEY", f"sk-SECRET{inside}more")
    assert main([url, "--model", "x"]) == 2
    err = capsys.readouterr().err
    assert "SAMEWISE_API_KEY" in err and "SECRET" not in err and not server.seen


@pytest.mark.parametrize(
    "answer",
    [
        b"",
        b"HTTP/1.1 200 OK\r\nContent-Length: 90\r\n\r\n{",
        reply({"data": []})[:-3],
        reply({"data": []}).replace(b"Length: ", b"Length: 9"),
    ],
)
def test_a_cut_off_list_of_models_is_not_called_empty(raw, capsys, answer):
    _, url = raw(answer)
    assert main([url]) == 2
    assert "lists no model" not in capsys.readouterr().err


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
