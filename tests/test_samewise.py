import json
import math
import random
import subprocess
import sys
from collections import Counter

import pytest
from faulty_server import FAULTS, HARMLESS, VOCABULARY, serve, softmax

from samewise.cli import PROMPTS, Server, Unusable, judge, main, name, run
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
        if c["verdict"] == "WRONG"
    }


@pytest.mark.parametrize("behavior", sorted(HARMLESS))
def test_a_correct_server_is_not_accused(start, behavior):
    result = run(Server(start(behavior), None, 30), PROMPTS, 300)
    verdicts = [c["verdict"] for c in result["checks"]]
    assert len(verdicts) == 8
    assert verdicts.count("ok") == (6 if behavior == "strict_openai" else 8), result["checks"]


@pytest.mark.parametrize("behavior", sorted(BLAMED))
def test_a_fault_is_found_and_nothing_else_is_blamed(start, behavior):
    assert wrong(run(Server(start(behavior), None, 30), PROMPTS, 300)) == BLAMED[behavior]


def test_a_sampler_stuck_on_an_unlisted_token_is_found():
    probs = {"a": 0.5, "b": 0.3, "c": 0.1}
    verdict, facts = judge(probs, Counter({"z": 300}), None, 1)
    assert (verdict, facts["always"]) == ("WRONG", "z")
    assert judge({"a": 0.999, "b": 0.001}, Counter({"a": 300}), None, 1)[0] == "unclear"


def test_a_hidden_penalty_contradicts_the_logprobs(start):
    # A penalty bends every setting, some of them too little to be sure. The plain request must show it.
    assert T1 in wrong(run(Server(start("repeats_the_prompt_penalty"), None, 30), PROMPTS, 300))
    assert set(BLAMED) | {"repeats_the_prompt_penalty"} == FAULTS


def test_command_line_reports_an_ignored_setting(start, capsys):
    assert main([start("ignores_top_k")]) == 1
    out = capsys.readouterr().out
    assert "tokens this setting rules out" in out
    assert "It looks ignored" in out
    assert "7 ok" in out and "1 WRONG" in out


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
    listed = {str(i): full[i] for i in range(5)}
    cold = softmax({i: logit / 0.5 for i, (_, _, logit) in enumerate(VOCABULARY)})
    inside = sum(cold[i] for i in range(5))
    for token, share in at_temperature(listed, 0.5).items():
        assert share == pytest.approx(cold[int(token)] / inside)
    assert at_temperature({"a": 1.0, "b": 0.0}, 0.5) == {"a": 1.0, "b": 0.0}


def test_no_cut_between_near_equal_tokens():
    assert cut({"a": 0.3, "b": 0.25, "c": 0.24, "d": 0.03, "e": 0.02})[0] == 3
    assert cut({"a": 0.2, "b": 0.19, "c": 0.185, "d": 0.18, "e": 0.175}) is None
    assert cut({"a": 0.97, "b": 0.01, "c": 0.01}) is None


def test_top_p_works_before_and_after_a_hidden_cut():
    probs = {"a": 0.30, "b": 0.25} | {str(i): 0.007 for i in range(18)}
    keep, top_p = cut(probs)
    assert keep == 2
    for scale in (1, sum(probs.values())):
        assert 0.30 / scale < top_p < 0.55 / scale
    # Seen on a real server: 0.39 / 0.73 is more than 0.39 + 0.09, so no top_p can mean the same to both.
    assert cut({"Hello": 0.39, "Sure": 0.09} | {str(i): 0.014 for i in range(18)}) == (2, None)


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
