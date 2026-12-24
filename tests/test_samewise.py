import json
import math
import random
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import pytest
from faulty_server import AMBIGUOUS, FAULTS, HARMLESS, VOCABULARY, serve, softmax

from samewise.cli import (
    DRIFT,
    PROMPTS,
    Refused,
    Server,
    Unusable,
    check_draws,
    explain,
    judge,
    main,
    name,
    plain,
    prepare,
    report,
    run,
)
from samewise.stats import at_temperature, chi2_tail, cut, fit

T1, T05, T15 = "temperature=1", "temperature=0.5", "temperature=1.5"
VALUES, NAMES, TOP_K, TOP_P, MIN_P = "logprob values", "logprob names", "top_k=2", "top_p", "min_p"

# What must be reported for each planted fault, and nothing else.
BLAMED = {
    "same_token_every_time": {T1, T05, T15, TOP_K, TOP_P, MIN_P},
    "ignores_temperature": {T05, T15},
    "inverts_temperature": {T05, T15},
    "ignores_top_k": {TOP_K},
    "top_k_off_by_one": {TOP_K},
    "ignores_top_p": {TOP_P},
    "top_p_drops_the_last": {TOP_P},
    "ignores_min_p": {MIN_P},
    "logprobs_depend_on_count": {VALUES},
    "names_the_likeliest_token": {NAMES},
    "names_the_likeliest_token_in_raw_bytes": {NAMES},
    "draws_any_token": {T1, T05, T15, TOP_K, TOP_P, MIN_P},
}


@pytest.fixture
def start():
    servers = []

    def begin(behavior):
        servers.append(serve(behavior))
        return f"http://127.0.0.1:{servers[-1].server_port}"

    yield begin
    for server in servers:
        server.shutdown()
        server.server_close()


def wrong(result):
    return {
        c["check"].split("=")[0] if c["check"].startswith(("top_p", "min_p")) else c["check"]
        for c in result["checks"]
        if c["verdict"] in ("WRONG", "IGNORED")
    }


@pytest.mark.parametrize("behavior", sorted(HARMLESS))
def test_a_correct_server_is_not_accused(start, behavior):
    result = run(Server(start(behavior), None, 30), PROMPTS, 300)
    verdicts = [c["verdict"] for c in result["checks"]]
    assert len(verdicts) == 8
    assert verdicts.count("ok") == (6 if behavior == "strict_openai" else 8), result["checks"]


def looks(monkeypatch, *drawn):
    """check_draws on these draws, one Counter or exception for each look."""
    left = list(drawn)

    def draw(*args):
        now = left.pop(0)
        if isinstance(now, Exception):
            raise now
        return [(token, plain(json.loads(token))) for token in now.elements()]

    monkeypatch.setattr("samewise.cli.draw", draw)
    listed = [('"a"', 0.5), ('"b"', 0.3), ('"c"', 0.1)]
    return check_draws(SimpleNamespace(texts={}), "", listed, 300, {"temperature": 1}, None)


STUCK, FITS = Counter({'"z"': 300}), Counter({'"a"': 167, '"b"': 100, '"c"': 33})


def test_stuck_only_in_the_second_look_can_be_reported(monkeypatch):
    check = looks(monkeypatch, Counter({'"c"': 299, '"a"': 1}), STUCK)
    assert check["verdict"] == "WRONG"
    assert "A fixed seed" in explain(check)[1][0]


def test_a_refused_seed_is_not_said_to_have_helped(monkeypatch):
    check = looks(monkeypatch, STUCK, Refused("no seed"), FITS)
    assert (check["verdict"], check["note"]) == ("unclear", "wrong once, not when repeated")


def test_a_crash_while_printing_is_no_verdict(start, monkeypatch, capsys):
    monkeypatch.setattr("samewise.cli.report", lambda *_: {}["oops"])
    assert main([start("correct"), "--draws", "100"]) == 2
    assert "unexpected KeyError" in capsys.readouterr().err


def test_a_fixed_seed_is_not_called_a_fault(start):
    checks = run(Server(start("starts_every_request_from_its_seed"), None, 30), PROMPTS, 300)["checks"]
    assert {c["verdict"] for c in checks} == {"ok", "unclear"}
    assert sum("unless a seed is sent" in c.get("note", "") for c in checks) == 6


def test_a_fixed_seed_with_drift_is_not_called_a_fault(start):
    server = Server(start("starts_from_its_seed_and_drifts"), None, 30)
    _, _, listed = prepare(server, PROMPTS)
    check = check_draws(server, PROMPTS[0], listed, 300, {"temperature": 1}, None)
    assert len([t for t in check["tokens"] if t["drawn"]]) > 1, "the draw must move for this test to mean anything"
    assert check["verdict"] == "unclear", check


UNLISTED = [("a", 0.5), ("b", 0.3), ("c", 0.1)]


@pytest.mark.parametrize(
    ("counts", "keep", "verdict"),
    [
        (Counter(a=5, b=3, c=1, other=291), None, "WRONG"),
        (Counter(a=150, b=90, c=30, other=30), None, "ok"),
        (Counter(a=138, b=84, c=28, other=50), None, "ok"),  # odd, but within a drift of 0.1 and chance
        (Counter(a=150, b=90, c=30, other=30), 2, "IGNORED"),
        (Counter(a=5, b=3, other=292), 2, "WRONG"),
        (Counter(a=185, b=113, other=2), 2, "unclear"),
        (Counter({"a": 5, "b": 3, "c": 1, "?": 291}), None, "unclear"),  # names that cannot be compared
    ],
)
def test_draws_that_the_server_did_not_list(counts, keep, verdict):
    assert judge(UNLISTED, counts, keep, 1)[0] == verdict


@pytest.mark.parametrize(
    ("verdicts", "code"),
    [
        ({"logprob values": "ok", "temperature=1": "unclear"}, 2),
        ({"logprob values": "unclear", "temperature=1": "ok"}, 0),
        ({"temperature=1": "ok", "top_k=2": "IGNORED"}, 3),
        ({"temperature=1": "WRONG", "top_k=2": "IGNORED"}, 1),
    ],
)
def test_exit_codes(monkeypatch, verdicts, code):
    checks = [{"check": name, "verdict": verdict} for name, verdict in verdicts.items()]
    monkeypatch.setattr("samewise.cli.Server", lambda *_: None)
    monkeypatch.setattr("samewise.cli.run", lambda *_: {"checks": checks})
    assert main(["http://127.0.0.1:9", "--json"]) == code


@pytest.mark.parametrize("behavior", sorted(AMBIGUOUS))
@pytest.mark.parametrize("n", [300, 1000])
def test_an_ambiguous_server_is_not_accused(start, behavior, n):
    checks = run(Server(start(behavior), None, 30), PROMPTS, n)["checks"]
    assert {c["verdict"] for c in checks} <= {"ok", "unclear"}, checks
    assert {c["verdict"] for c in checks if c["check"].startswith("temp")} == {"ok"}, checks


@pytest.mark.parametrize("behavior", sorted(BLAMED))
def test_a_fault_is_found_and_nothing_else_is_blamed(start, behavior):
    result = run(Server(start(behavior), None, 30), PROMPTS, 300)
    assert wrong(result) == BLAMED[behavior]
    verdicts = {c["verdict"] for c in result["checks"]} - {"ok", "unclear"}
    assert verdicts == {"IGNORED" if behavior.startswith("ignores") else "WRONG"}


def test_a_sampler_stuck_on_an_unlisted_token_is_found():
    listed = [("a", 0.5), ("b", 0.3), ("c", 0.1)]
    verdict, facts = judge(listed, Counter({"z": 300}), None, 1)
    assert (verdict, facts["always"]) == ("WRONG", "z")
    assert judge([("a", 0.999), ("b", 0.001)], Counter({"a": 300}), None, 1)[0] == "unclear"


def test_a_hidden_penalty_contradicts_the_logprobs(start):
    # A penalty bends every setting, some of them too little to be sure. The plain request must show it.
    result = run(Server(start("repeats_the_prompt_penalty"), None, 30), PROMPTS, 300)
    assert T1 in wrong(result)
    text = report(result, False)
    assert text.count("Also possible: a penalty") == text.count("\nWRONG") > 0
    assert set(BLAMED) | {"repeats_the_prompt_penalty"} == FAULTS


def test_command_line_reports_an_ignored_setting(start, capsys):
    assert main([start("ignores_top_k")]) == 3
    out = capsys.readouterr().out
    assert "tokens this setting rules out" in out
    assert "Does the server support it?" in out and "WRONG" not in out
    assert "7 ok" in out and "1 IGNORED" in out


def test_command_line_json_and_exit_code_of_a_correct_server(start, capsys):
    assert main([start("correct") + "/v1/", "--json", "--draws", "100"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["model"] == "known-odds"
    # model list, 2 for each of 4 prompts and 1 to find the settings, 4 rounds of 3 counts, 6 settings
    assert 1 + 9 + 12 + 600 <= result["requests"] <= 1 + 9 + 12 + 1200


@pytest.mark.parametrize(
    ("behavior", "message"),
    [
        ("always_thinks_first", "always the same"),
        ("no_logprobs", "no alternatives"),
        ("not_a_number", "impossible logprob"),
        ("redirects", "HTTP 302"),
    ],
)
def test_no_verdict_without_evidence(start, capsys, behavior, message):
    assert main([start(behavior)]) == 2
    assert message in capsys.readouterr().err


def test_answers_that_stop_at_once_are_not_called_wrong(start):
    checks = run(Server(start("often_stops_at_once"), None, 30), PROMPTS, 300)["checks"]
    assert {c["verdict"] for c in checks[2:]} == {"unclear"}


def test_no_server_and_no_http_address(capsys):
    assert main(["http://127.0.0.1:9", "--model", "x"]) == 2
    assert main(["file:///etc/passwd"]) == 2
    assert "no usable answer" in capsys.readouterr().err
    with pytest.raises(Unusable):
        Server("ftp://example.org", "x", 1)


def test_runs_as_a_module():
    done = subprocess.run([sys.executable, "-m", "samewise", "--version"], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "0.1.0"


def test_a_token_cannot_control_the_terminal():
    assert "\x1b" not in name({"token": "\x1b[31m", "bytes": None})
    assert name({"token": "\ufffd", "bytes": [0xF0, 0x9F]}) != name({"token": "\ufffd", "bytes": [0x8C, 0x9E]})


def test_chi_square_tail_against_a_printed_table():
    # Critical values for 5 % and 0.1 %, NIST/SEMATECH e-Handbook, section 1.3.6.7.4
    for df, five, tenth in [(1, 3.841, 10.828), (2, 5.991, 13.816), (5, 11.070, 20.515), (10, 18.307, 29.588)]:
        assert chi2_tail(five, df) == pytest.approx(0.05, abs=2e-4)
        assert chi2_tail(tenth, df) == pytest.approx(0.001, abs=1e-5)
    assert chi2_tail(0, 3) == 1


def test_shares_do_not_depend_on_unlisted_tokens():
    full = softmax({i: logit for i, (_, _, logit) in enumerate(VOCABULARY)})
    cold = softmax({i: logit / 0.5 for i, (_, _, logit) in enumerate(VOCABULARY)})
    inside = sum(cold[i] for i in range(5))
    for token, share in at_temperature([(str(i), full[i]) for i in range(5)], 0.5).items():
        assert share == pytest.approx(cold[int(token)] / inside)


def test_two_tokens_with_one_name_keep_their_own_weights():
    assert at_temperature([("a", 0.3), ("b", 0.3), ("a", 0.1)], 0.5) == pytest.approx({"a": 10 / 19, "b": 9 / 19})


def test_a_name_on_both_sides_of_a_cut_is_left_out():
    listed = [("a", 0.3), ("b", 0.3), ("a", 0.1), ("c", 0.05)]
    assert judge(listed, Counter(a=150, b=150), 2, 1)[0] == "unclear"
    assert judge(listed, Counter(a=100, b=100, c=100), 2, 1)[0] != "ok"


def listing(*probs):
    return [(str(i), p) for i, p in enumerate(probs)]


def test_a_cut_only_where_the_allowed_drift_cannot_move_it():
    assert cut(listing(0.3, 0.25, 0.24, 0.03, 0.02))[0] == 3
    assert cut(listing(0.2, 0.19, 0.185, 0.18, 0.175)) is None
    assert cut(listing(0.97, 0.01, 0.01)) is None
    keep, min_p, _ = cut(listing(0.3, 0.2, 0.155, 0.13, 0.11))  # 1.29 is enough for top_k, not for min_p
    assert (keep, min_p) == (2, None)
    keep, min_p, _ = cut(listing(0.3, 0.2, 0.1, 0.09))
    assert keep == 2 and 0.1 / 0.3 * math.exp(2 * DRIFT) < min_p < 0.2 / 0.3 * math.exp(-2 * DRIFT)


def test_top_p_works_before_and_after_a_hidden_cut():
    listed = listing(0.30, 0.25, *[0.007] * 18)
    keep, _, top_p = cut(listed)
    assert keep == 2
    for scale in (1, sum(p for _, p in listed)):
        assert 0.30 / scale < top_p < 0.55 / scale
    # Seen on a real server: 0.39 / 0.73 is more than 0.39 + 0.09, so no top_p can mean the same to both.
    assert cut(listing(0.39, 0.09, *[0.014] * 18))[2] is None


def test_a_few_ruled_out_draws_are_not_enough():
    listed = listing(0.5, 0.3, 0.1)
    assert judge(listed, Counter({"0": 185, "1": 111, "2": 4}), 2, 1)[0] == "unclear"
    assert judge(listed, Counter({"0": 180, "1": 100, "2": 20}), 2, 1)[0] == "IGNORED"  # as without top_k
    assert judge(listed, Counter({"0": 100, "1": 180, "2": 20}), 2, 1)[0] == "WRONG"


def test_fit_says_nothing_about_too_few_draws():
    assert fit({"a": 0.5, "b": 0.5}, {"a": 3, "b": 3}) is None
    assert fit({"a": 0.99, "b": 0.01}, {"a": 100}) is None


def test_fit_is_uniform_enough_when_nothing_is_wrong():
    rng = random.Random(1)
    shares = {str(i): w for i, w in enumerate([0.45, 0.2, 0.1, 0.1, 0.05, 0.04, 0.03, 0.03])}
    low = 0
    for _ in range(2000):
        drawn = rng.choices(list(shares), shares.values(), k=300)
        p = fit(shares, {t: drawn.count(t) for t in shares})
        assert p is not None and not math.isnan(p)
        low += p < 0.05
    assert 60 <= low <= 145  # 100 expected
