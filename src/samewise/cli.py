"""samewise: does your LLM server sample the way you asked?"""

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from http.client import RemoteDisconnected
from typing import Any

from samewise import __version__
from samewise.stats import LEAST_EXPECTED, at_temperature, cut, fit

# Each has several plausible first words. The one with the clearest cut is used.
PROMPTS = (
    "Write one sentence about anything.",
    "Say one random English word and nothing else.",
    "Name a color. Answer with one word.",
    "Pick a letter from A to Z. Answer with the letter only.",
)
# Everything that changes the odds, switched off. Servers disagree on the names and on what "off" is.
NEUTRAL: tuple[dict[str, float], ...] = (
    {"top_k": 0, "min_p": 0, "repetition_penalty": 1, "repeat_penalty": 1},
    {"top_k": -1, "min_p": 0, "repetition_penalty": 1},
    {},
)
ALPHA = 0.001  # must be beaten twice, by two separate sets of draws
DRIFT = 0.1  # nats; llama-server moved a listed token by up to 0.06 between identical requests
WORKERS = 4
COLORS = {"WRONG": "31;1", "ok": "32", "unclear": "33;1", "refused": "33;1"}


class Refused(Exception):
    """The server answered this request with a 4xx status."""


class Unusable(Exception):
    """No verdict is possible."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Python would send the key along to wherever a redirect points."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


class Server:
    def __init__(self, url: str, model: str | None, timeout: float) -> None:
        url = url if "://" in url else f"http://{url}"
        if not url.startswith(("http://", "https://")):
            raise Unusable(f"not an HTTP address: {url}")
        self.url = url.rstrip("/").removesuffix("/v1")
        self.timeout = timeout
        self.opener = urllib.request.build_opener(NoRedirect)
        self.requests = 0
        self.misnamed: list[tuple[str, str]] = []  # what the logprobs named, what the answer said
        self.base: dict[str, Any] = {}
        self.model = model or self.first_model()

    def call(self, path: str, body: Mapping[str, Any] | None = None) -> Any:
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("SAMEWISE_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data, headers)  # noqa: S310 (scheme checked above)
        self.requests += 1
        try:
            with self.opener.open(request, timeout=self.timeout) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as error:
            text = ascii(error.read(300).decode(errors="replace"))
            if 400 <= error.code < 500 and error.code not in (401, 403, 404, 408, 429):
                raise Refused(f"HTTP {error.code}: {text}") from None
            raise Unusable(f"{self.url}{path} answered HTTP {error.code}: {text}") from None
        except RemoteDisconnected:  # some servers do this instead of answering "bad request"
            raise Refused("the server closed the connection without an answer") from None
        except (OSError, ValueError) as error:
            raise Unusable(f"no usable answer from {self.url}{path}: {error}") from None

    def first_model(self) -> str:
        try:
            return str(self.call("/v1/models")["data"][0]["id"])
        except (Refused, LookupError, TypeError):
            raise Unusable("the server lists no model; name one with --model") from None

    def ask(self, prompt: str, tokens: int, top: int, **settings: float) -> tuple[list[dict[str, Any]], str]:
        """The logprobs entries of one answer, one for each generated token, and its text."""
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": tokens,
            "logprobs": True,
            "top_logprobs": top,
            "temperature": 1,
            "top_p": 1,
            **self.base,
            **settings,
        }
        reply = self.call("/v1/chat/completions", body)
        try:
            choice = reply["choices"][0]
            text = choice["message"].get("content") or ""
            entries = (choice.get("logprobs") or {}).get("content") or []
            for entry in entries:
                for item in (entry, *entry["top_logprobs"]):
                    if not isinstance(item["token"], str) or not float(item["logprob"]) <= 0.01:
                        raise Unusable(f"the server returned an impossible logprob: {item['logprob']}")
        except (LookupError, TypeError, ValueError, AttributeError):
            raise Unusable("the answer has no logprobs in the OpenAI chat format") from None
        return list(entries), str(text)


def name(entry: Mapping[str, Any]) -> str:
    """A printable name. Part of a character has no text of its own, so its bytes tell it apart."""
    raw = entry.get("bytes")
    if raw and "\ufffd" in entry["token"]:
        return "bytes " + " ".join(f"{b:02x}" for b in raw)
    return json.dumps(entry["token"])  # ASCII only, so a token cannot control the terminal


def plain(text: str) -> str:
    """Without the marks that some servers leave in token names for a space or a line break, and trimmed."""
    return text.replace("\u0120", " ").replace("\u2581", " ").replace("\u010a", "\n").strip()


def odds(entry: Mapping[str, Any]) -> dict[str, float]:
    """Probability of each listed token. Two tokens with the same text are added up."""
    probs: dict[str, float] = {}
    for item in entry["top_logprobs"]:
        probs[name(item)] = probs.get(name(item), 0) + math.exp(item["logprob"])
    return probs


def prepare(server: Server, prompts: tuple[str, ...]) -> tuple[str, int, dict[str, float]]:
    """Find neutral settings and a list length the server takes, and the prompt that tells most."""
    error: Exception | None = None
    for base in NEUTRAL:
        for top in (20, 10, 5):
            server.base = base
            try:
                server.ask(prompts[0], 1, top)
            except Refused as refusal:
                error = refusal
                continue
            best: tuple[float, str, dict[str, float]] | None = None
            for prompt in prompts:
                server.ask(prompt, 1, top)  # fills the prompt cache, so that later requests all take one path
                entries, _ = server.ask(prompt, 1, top)
                probs = odds(entries[0]) if entries else {}
                if len(probs) < 3:
                    continue
                limits = cut(probs)
                score = (0 if limits is None else 2 if limits[1] else 1) + sum(probs.values()) - max(probs.values())
                if best is None or score > best[0]:
                    best = (score, prompt, probs)
            if best is None:
                raise Unusable("the server lists no alternatives (top_logprobs) for the first token")
            if max(best[2].values()) > 0.95:
                raise Unusable(
                    "the first token is always the same, so there is nothing to compare; "
                    "try another --prompt or switch the model's thinking off"
                )
            return best[1], top, best[2]
    raise Unusable(f"the server refuses logprobs: {error}")


def draw(
    server: Server, prompt: str, n: int, settings: Mapping[str, float], probs: Mapping[str, float]
) -> Counter[str]:
    """First tokens of n separate requests. An answer without any token counts as ''."""
    by_text: dict[str, str] = {}
    for token in probs:
        if token.startswith('"'):
            by_text.setdefault(plain(json.loads(token)), token)

    def one(_: int) -> str:
        entries, text = server.ask(prompt, 1, 1, **settings)
        if not entries:
            return ""
        named, said = plain(entries[0]["token"]), plain(text)
        if named == said or not said:
            return name(entries[0])
        # The logprobs name one token and the answer has another. The answer is what the user gets.
        server.misnamed.append((name(entries[0]), json.dumps(text)))
        return "" if "\ufffd" in said else by_text.get(said, json.dumps(text))

    with ThreadPoolExecutor(WORKERS) as pool:
        return Counter(pool.map(one, range(n)))


def judge(
    probs: Mapping[str, float], counts: Counter[str], keep: int | None, temperature: float
) -> tuple[str, dict[str, Any]]:
    """Compare draws with the shares that the server's own logprobs imply."""
    ranked = sorted(probs, key=lambda token: -probs[token])
    kept = ranked[:keep]
    n = counts.total() - counts[""]
    if counts[""] >= LEAST_EXPECTED:  # the model ended its answer, and the draw does not name that token
        return "unclear", {"note": f"{counts['']} answers came back without a token"}
    outside = n - sum(counts[token] for token in kept) if keep else 0
    shares = at_temperature({token: probs[token] for token in kept}, temperature)
    p = fit(shares, counts)
    facts: dict[str, Any] = {"p": p, "ruled_out": outside, "draws": n}
    facts["tokens"] = [
        {"token": t, "expected": shares.get(t, 0.0), "drawn": counts[t] / n} for t in ranked[: (keep or 3) + 2]
    ]
    # No listed or unlisted token is likelier than the first share, so n equal draws have at most this chance.
    stuck = len(counts) == 1 and n > 0 and max(shares.values()) ** n < ALPHA
    facts["always"] = next(iter(counts)) if stuck else None
    if outside or stuck or (p is not None and p < ALPHA):
        untouched = fit(at_temperature(probs, 1), counts)
        facts["looks_ignored"] = untouched is not None and untouched >= ALPHA
        return "WRONG", facts
    # A server may stop at once, or draw mostly tokens it did not list. Then too little is left to judge.
    if p is None or sum(counts[t] for t in kept) < n / 5:
        return "unclear", facts
    return "ok", facts


def check_draws(
    server: Server, prompt: str, probs: Mapping[str, float], n: int, setting: dict[str, float], keep: int | None
) -> dict[str, Any]:
    result: dict[str, Any] = {"check": " ".join(f"{k}={v:g}" for k, v in setting.items())}
    temperature = setting.get("temperature", 1)
    try:
        verdict, facts = judge(probs, draw(server, prompt, n, setting, probs), keep, temperature)
        if verdict == "WRONG":  # chance and a one-time hiccup do not repeat
            verdict, facts = judge(probs, draw(server, prompt, n, setting, probs), keep, temperature)
            if verdict != "WRONG":
                return result | {"verdict": "unclear", "note": "wrong once, right when repeated"} | facts
    except Refused as refusal:
        return result | {"verdict": "refused", "note": str(refusal)}
    return result | {"verdict": verdict} | facts


def check_counts(server: Server, prompt: str, top: int) -> dict[str, Any]:
    """Ask for 1, 5 and 20 alternatives. The logprob of a token must not depend on it."""
    result: dict[str, Any] = {"check": "logprob values"}
    seen: dict[tuple[int, str], dict[int, list[float]]] = {}
    chosen: set[tuple[str, ...]] = set()
    for _ in range(4):  # taking turns, so that a slow change over time hits every count alike
        for count in sorted({1, 5, top}):
            try:
                entries, _ = server.ask(prompt, 12, count, temperature=0)
            except Refused as refusal:
                return result | {"verdict": "refused", "note": str(refusal)}
            chosen.add(tuple(name(entry) for entry in entries))
            for place, entry in enumerate(entries):
                values: dict[str, float] = {}
                for item in (entry, *entry["top_logprobs"]):  # of two tokens with the same text, the likelier one
                    values[name(item)] = max(values.get(name(item), -math.inf), float(item["logprob"]))
                for token, logprob in values.items():
                    seen.setdefault((place, token), {}).setdefault(count, []).append(logprob)
    # Only compare places where every answer had the same text before it.
    same = 0
    for places in zip(*chosen, strict=False):
        same += 1
        if len(set(places)) > 1:
            break
    worst: tuple[float, str, int, dict[int, list[float]]] | None = None
    for (place, token), by_count in seen.items():
        if place >= same or len(by_count) < 2:
            continue
        # The distance between the ranges, so that noise within one count does not add to it.
        gap = max(min(a) - max(b) for a in by_count.values() for b in by_count.values())
        if worst is None or gap > worst[0]:
            worst = (gap, token, place, by_count)
    if worst is None:
        return result | {"verdict": "unclear", "note": "nothing to compare"}
    gap, token, place, by_count = worst
    result |= {
        "verdict": "WRONG" if gap > DRIFT else "ok",
        "largest_change": max(gap, 0.0),
        "places": same,
        "most": top,
    }
    if gap > DRIFT:
        result["values"] = {str(count): seen_at[0] for count, seen_at in sorted(by_count.items())}
        result |= {"token": token, "place": place + 1}
    return result


def check_names(server: Server, draws: int) -> dict[str, Any]:
    wrong = len(server.misnamed)
    verdict = "WRONG" if wrong >= LEAST_EXPECTED else "unclear" if wrong else "ok"
    result: dict[str, Any] = {"check": "logprob names", "verdict": verdict, "misnamed": wrong, "answers": draws}
    return result | {"example": server.misnamed[0]} if wrong else result


def run(server: Server, prompts: tuple[str, ...], n: int) -> dict[str, Any]:
    prompt, top, probs = prepare(server, prompts)
    checks = [check_counts(server, prompt, top)]
    settings: list[tuple[dict[str, float], int | None]] = [({"temperature": t}, None) for t in (1, 0.5, 1.5)]
    chosen = cut(probs)
    if chosen:
        # Three ways to ask for the same tokens.
        keep, top_p = chosen
        ranked = sorted(probs.values(), reverse=True)
        min_p = round(math.sqrt(ranked[keep - 1] * ranked[keep]) / ranked[0], 3)
        settings += [({"top_k": keep}, keep), ({"min_p": min_p}, keep)]
        if top_p:
            settings.append(({"top_p": top_p}, keep))
    before = server.requests
    checks += [check_draws(server, prompt, probs, n, setting, kept) for setting, kept in settings]
    checks.insert(1, check_names(server, server.requests - before))
    for untested in ("top_k", "min_p", "top_p") if not chosen else () if chosen[1] else ("top_p",):
        note = "no clear gap between the likeliest tokens; try --prompt"
        checks.append({"check": untested, "verdict": "unclear", "note": note})
    return {
        "url": server.url,
        "model": server.model,
        "prompt": prompt,
        "neutral_settings": {"temperature": 1, "top_p": 1, **server.base},
        "requests": server.requests,
        "checks": checks,
    }


def explain(check: Mapping[str, Any]) -> tuple[str, list[str]]:
    """One line about a check, and more lines if it is wrong."""
    if "largest_change" in check:
        if check["verdict"] == "ok":
            return f"the same for 1 to {check['most']} top_logprobs, over {check['places']} tokens", []
        values = ", ".join(f"{value:.2f} with {count}" for count, value in check["values"].items())
        return "a logprob changes with the number you ask for", [f"token {check['place']}, {check['token']}: {values}"]
    if "misnamed" in check:
        if check["verdict"] == "ok":
            return "the logprobs name the token that is in the answer", []
        named, said = check["example"]
        return (
            f"{check['misnamed']} of {check['answers']} answers differ from the token their logprobs name",
            [f"for example, the logprobs name {named} and the answer is {said}"],
        )
    if "draws" not in check:
        return str(check["note"]), []
    p = check.get("p")
    fits = "" if p is None else f" (p = {p:.2g})" if p >= 1e-20 else " (p < 1e-20)"
    if check["verdict"] != "WRONG":
        note = check.get("note", "too few draws are tokens that the logprobs list")
        return (f"{check['draws']} draws fit the logprobs{fits}" if check["verdict"] == "ok" else note), []
    if token := check["always"]:
        share = next((f"{t['expected']:.0%}" for t in check["tokens"] if t["token"] == token), "rare")
        return f"all {check['draws']} draws are the same token, {token[:13]} (should be {share})", []
    if check["ruled_out"]:
        line = f"{check['ruled_out']} of {check['draws']} draws are tokens this setting rules out"
    else:
        line = f"{check['draws']} draws do not fit the logprobs{fits}"
    rows = [f"{'token':<14}{'should be':>10}{'drawn':>8}"]
    rows += [f"{t['token'][:13]:<14}{t['expected']:>10.0%}{t['drawn']:>8.0%}" for t in check["tokens"]]
    if check["looks_ignored"] and check["check"] != "temperature=1":
        rows.append("It looks ignored: the draws fit the request without it.")
    return line, rows


def report(result: Mapping[str, Any], color: bool) -> str:
    def paint(text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if color else text

    lines = [f"{ascii(result['model'])[1:-1]} at {result['url']}", f"prompt: {ascii(result['prompt'])[1:-1]}", ""]
    for check in result["checks"]:
        line, more = explain(check)
        verdict = check["verdict"]
        lines.append(f"{paint(f'{verdict:<8}', COLORS[verdict])}{check['check']:<17}{line}")
        lines += [paint(f"{'':<25}{row}", "2") for row in more]
    tally = Counter(check["verdict"] for check in result["checks"])
    lines += ["", ", ".join(f"{tally[v]} {v}" for v in COLORS if tally[v]) + f" ({result['requests']} requests)"]
    return "\n".join(lines)


def draws(text: str) -> int:
    n = int(text)
    # With more draws, the rounding differences of a correct server start to look like faults (docs/method.md).
    if not 100 <= n <= 1000:
        raise argparse.ArgumentTypeError("must be from 100 to 1000")
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="samewise", description=__doc__)
    parser.add_argument("url", help="address of the server, for example http://127.0.0.1:8080")
    parser.add_argument("--model", help="default: the first one the server lists")
    parser.add_argument("--prompt", help="ask this instead of the built-in prompts")
    parser.add_argument("--draws", type=draws, default=300, help="requests for each setting (default: 300)")
    parser.add_argument("--timeout", type=float, default=120, help="seconds for one request (default: 120)")
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    try:
        server = Server(args.url, args.model, args.timeout)
        result = run(server, (args.prompt,) if args.prompt else PROMPTS, args.draws)
    except (Unusable, Refused) as error:
        print(f"samewise: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    print(json.dumps(result, indent=2) if args.json else report(result, color))
    verdicts = {check["verdict"] for check in result["checks"]}
    return 1 if "WRONG" in verdicts else 0 if "ok" in verdicts else 2
