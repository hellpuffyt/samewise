"""samewise: does your LLM server sample the way you asked?"""

import argparse
import ipaddress
import json
import math
import os
import random
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException, RemoteDisconnected
from typing import Any

from samewise import __version__
from samewise.stats import LEAST_EXPECTED, Listed, at_temperature, cut, fit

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
AGAIN = "wrong once, not when repeated"
UNKNOWN = "?"  # not a name: names have quotes or start with "bytes"
FAULTY = ("WRONG", "IGNORED")
LARGEST_REPLY = 8_000_000  # bytes
COLORS = {"WRONG": "31;1", "IGNORED": "33;1", "ok": "32", "unclear": "33;1", "refused": "33;1"}


class Refused(Exception):
    """The server answered this request with a 4xx status."""


class Unusable(Exception):
    """No verdict is possible."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Python would send the key along to wherever a redirect points."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def safe(text: object) -> str:
    """ASCII without control characters, so that a server cannot control the terminal."""
    return ascii(str(text))[1:-1]


def api_key() -> str:
    key = os.environ.get("SAMEWISE_API_KEY", "").strip()
    if not (key.isascii() and key.isprintable()):
        raise Unusable("SAMEWISE_API_KEY has a character that cannot be sent, such as a line break")
    return key


def without_key(text: str) -> str:
    """For everything that is printed. Shorter keys are placeholders such as "none", and also ordinary words."""
    key = os.environ.get("SAMEWISE_API_KEY", "").strip()
    if len(key) >= 8:
        once = json.dumps(key)[1:-1]
        for form in (json.dumps(once)[1:-1], once, ascii(key)[1:-1], key):  # as printed, if it has \\ or a quote
            text = text.replace(form, "***")
    return text


def host_of(url: str) -> str:
    try:
        parts = urllib.parse.urlsplit(url)
        host, _ = parts.hostname, parts.port  # an impossible port raises here
    except ValueError as error:
        raise Unusable(f"not a usable address: {error}") from None
    if parts.scheme not in ("http", "https") or not host:
        raise Unusable("not an HTTP address")
    if "@" in parts.netloc:
        raise Unusable("leave name and password out of the address; a key goes in SAMEWISE_API_KEY")
    return host


def is_near(host: str) -> bool:
    """Whether every address of this host is on this machine or a private network."""
    try:
        found = {str(info[4][0]).split("%")[0] for info in socket.getaddrinfo(host, None)}
    except (OSError, UnicodeError):
        raise Unusable("the name of the server cannot be found") from None
    return all(ipaddress.ip_address(address).is_private for address in found)


class Server:
    def __init__(self, url: str, model: str | None, timeout: float) -> None:
        host_of(url)
        self.url = url.rstrip("/").removesuffix("/v1")
        self.timeout = timeout
        self.opener = urllib.request.build_opener(NoRedirect, urllib.request.ProxyHandler({}))
        self.requests = 0
        self.texts: dict[str, Counter[str]] = {}  # name in the logprobs -> texts that came with it
        self.base: dict[str, Any] = {}
        self.model = model or self.first_model()

    def call(self, path: str, body: Mapping[str, Any] | None = None) -> Any:
        headers = {"Content-Type": "application/json"}
        if key := api_key():
            headers["Authorization"] = f"Bearer {key}"
        self.requests += 1
        try:
            data = None if body is None else json.dumps(body).encode()
            request = urllib.request.Request(self.url + path, data, headers)  # noqa: S310 (checked in host_of)
            with self.opener.open(request, timeout=self.timeout) as reply:
                return json.loads(self.read(reply))
        except urllib.error.HTTPError as error:
            try:
                text = without_key(self.read(error).decode(errors="replace"))[:300]  # a cut key would not be found
            except (OSError, HTTPException, Unusable):
                text = ""
            if 400 <= error.code < 500 and error.code not in (401, 403, 404, 408, 429):
                raise Refused(f"HTTP {error.code}: {text}") from None
            raise Unusable(f"{self.url}{path} answered HTTP {error.code}: {text}") from None
        except RemoteDisconnected:  # some servers do this instead of answering "bad request"
            raise Refused("the server closed the connection without an answer") from None
        except (OSError, ValueError, HTTPException, RecursionError) as error:
            raise Unusable(f"no usable answer from {self.url}{path}: {type(error).__name__} {error}") from None

    def read(self, reply: Any) -> bytes:
        """The whole answer. A timeout in Python counts from the last byte, so a slow drip would never end."""
        end = time.monotonic() + self.timeout
        data = b""
        while chunk := reply.read1(65536):
            data += chunk
            if len(data) > LARGEST_REPLY or time.monotonic() > end:
                raise Unusable("the answer is too long or too slow")
        length = reply.headers.get("Content-Length", "")
        if length.isdigit() and len(data) < int(length):
            raise Unusable("the answer was cut off")
        return data

    def first_model(self) -> str:
        try:
            return str(self.call("/v1/models")["data"][0]["id"])
        except Refused as refusal:
            raise Unusable(f"no list of models, so name one with --model: {refusal}") from None
        except (LookupError, TypeError):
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
                    token, logprob, raw = item["token"], item["logprob"], item.get("bytes")
                    if type(logprob) not in (int, float) or not logprob <= 0.01:
                        raise Unusable(f"the server returned an impossible logprob: {logprob}")
                    if not isinstance(token, str) or not all(type(b) is int for b in raw or []):
                        raise TypeError
        except (LookupError, TypeError, AttributeError):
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


def reference(entry: Mapping[str, Any]) -> Listed:
    """Name and probability of each listed token. -9999 is how some servers write "not known"."""
    listed = [(name(item), math.exp(item["logprob"])) for item in entry["top_logprobs"] if item["logprob"] > -100]
    return sorted(listed, key=lambda item: -item[1])


def prepare(server: Server, prompts: tuple[str, ...]) -> tuple[str, int, Listed]:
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
            best: tuple[float, str, Listed] | None = None
            for prompt in prompts:
                server.ask(prompt, 1, top)  # fills the prompt cache, so that later requests all take one path
                entries, _ = server.ask(prompt, 1, top)
                listed = reference(entries[0]) if entries else []
                if len(listed) < 3:
                    continue
                limits = cut(listed)
                clear = 0 if limits is None else 1 + sum(limit is not None for limit in limits[1:])
                score = clear + sum(p for _, p in listed[1:])
                if best is None or score > best[0]:
                    best = (score, prompt, listed)
            if best is None:
                raise Unusable("the server lists no alternatives (top_logprobs) for the first token")
            if best[2][0][1] > 0.95:
                raise Unusable(
                    "the first token is always the same, so there is nothing to compare; "
                    "try another --prompt or switch the model's thinking off"
                )
            return best[1], top, best[2]
    raise Unusable(f"the server refuses logprobs: {error}")


def contradicts(server: Server, listed: Listed, named: str) -> bool:
    """Whether the logprobs named a token that is not the one in the answer.

    A name that differs from the text proves nothing: some servers write names in another way. It is proof if
    one name came with several texts, or if the text is the name of another listed token.
    """
    texts = server.texts[named]
    others = {plain(json.loads(other)) for other, _ in listed if other != named and other.startswith('"')}
    own = plain(json.loads(named)) if named.startswith('"') else None
    return len(texts) > 1 or any(text != own and text in others for text in texts)


def draw(
    server: Server, prompt: str, n: int, settings: Mapping[str, float], seeded: bool = False
) -> list[tuple[str, str]]:
    """Name and text of the first token of n separate requests. Both are '' if there was no token."""
    numbers = random.Random(n)  # noqa: S311
    seeds = [{"seed": numbers.getrandbits(31)} if seeded else {} for _ in range(n)]

    def one(seed: Mapping[str, float]) -> tuple[str, str]:
        entries, text = server.ask(prompt, 1, 1, **settings, **seed)
        return (name(entries[0]), plain(text)) if entries else ("", "")

    with ThreadPoolExecutor(WORKERS) as pool:
        drawn = list(pool.map(one, seeds))
    for named, said in drawn:
        if named and said:
            server.texts.setdefault(named, Counter())[said] += 1
    return drawn


def by_text(listed: Listed, drawn: list[tuple[str, str]]) -> tuple[Listed, Counter[str]]:
    """Use the texts instead of the names, for a server whose names are wrong.

    Only ASCII names can be compared with a text without knowing how the server writes the others. The rest
    becomes "?", which is left out.
    """

    def label(text: str) -> str:
        return json.dumps(text) if text.isascii() else UNKNOWN

    names = [(label(plain(json.loads(n))) if n.startswith('"') else UNKNOWN, p) for n, p in listed]
    return names, Counter(label(said) if said else "" for _, said in drawn)


def too_many_unlisted(listed: Listed, unlisted: int, n: int) -> tuple[bool, float]:
    """Whether more draws than possible, at temperature 1, are tokens that the server did not list. And the limit.

    Fewer is no fault: a server may drop unlikely tokens by a default of its own.
    """
    limit = 1 - math.exp(-DRIFT) * min(sum(p for _, p in listed), 1.0)
    p = fit({"unlisted": limit, "listed": 1 - limit}, Counter(unlisted=unlisted, listed=n - unlisted))
    return unlisted > limit * n and p is not None and p < ALPHA, limit


def judge(listed: Listed, counts: Counter[str], keep: int | None, temperature: float) -> tuple[str, dict[str, Any]]:
    """Compare draws with the shares that the server's own logprobs imply."""
    if counts[""] >= LEAST_EXPECTED:  # the model ended its answer, and the draw does not name that token
        return "unclear", {"note": f"{counts['']} answers came back without a token"}
    kept, cut_off = listed[:keep], listed[keep:] if keep else []
    # A name on both sides of the cut stands for two tokens, and a draw does not tell which one it was.
    unknown = {UNKNOWN} | {n for n, _ in kept} & {n for n, _ in cut_off}
    n = counts.total() - counts[""]
    unlisted = sum(times for name, times in counts.items() if name not in {"", UNKNOWN} | {n for n, _ in listed})
    outside = sum(counts[name] for name in {name for name, _ in cut_off} - unknown) + (unlisted if keep else 0)
    too_many, limit = too_many_unlisted(listed, unlisted, n)
    usable = [(name, p) for name, p in kept if name not in unknown]
    if not usable:
        return "unclear", {"note": "the likeliest tokens cannot be told apart by name"}
    shares = at_temperature(usable, temperature)
    p = fit(shares, counts)
    facts: dict[str, Any] = {"p": p, "ruled_out": outside, "draws": n}
    names = list(dict.fromkeys(name for name, _ in listed if name not in unknown))
    facts["tokens"] = [
        {"token": t, "expected": shares.get(t, 0.0), "drawn": counts[t] / n} for t in names[: (keep or 3) + 2]
    ]
    # No listed or unlisted token is likelier than the first share, so n equal draws have at most this chance.
    drawn = [name for name in counts if counts[name]]
    stuck = len(drawn) == 1 and drawn[0] not in unknown and max(shares.values()) ** n < ALPHA
    facts["always"] = drawn[0] if stuck else None
    if too_many and not keep and temperature == 1:
        return "WRONG", facts | {"unlisted": unlisted, "limit": limit}
    if outside >= LEAST_EXPECTED or stuck or (p is not None and p < ALPHA):
        untouched = fit(at_temperature([item for item in listed if item[0] not in unknown], 1), counts)
        if not too_many and untouched is not None and untouched >= ALPHA and (keep or temperature != 1):
            return "IGNORED", facts
        return "WRONG", facts
    if outside:
        return "unclear", facts | {"note": f"{outside} draws are ruled out, too few to be sure"}
    # A server may stop at once, or draw mostly tokens it did not list. Then too little is left to judge.
    if p is None or sum(counts[t] for t in shares) < n / 5:
        return "unclear", facts
    return "ok", facts


def check_draws(
    server: Server, prompt: str, listed: Listed, n: int, setting: dict[str, float], keep: int | None
) -> dict[str, Any]:
    result: dict[str, Any] = {"check": " ".join(f"{k}={v:g}" for k, v in setting.items())}

    def look(seeded: bool = False) -> tuple[str, dict[str, Any]]:
        drawn = draw(server, prompt, n, setting, seeded)
        names, counts = listed, Counter(named for named, _ in drawn)
        if any(contradicts(server, listed, named) for named in server.texts):
            names, counts = by_text(listed, drawn)
        # A name that is not listed proves nothing if the text is, or if the names are wrong anyway.
        known = {name for name, _ in names} | {""}
        texts = {plain(json.loads(name)) for name in known if name.startswith('"')}
        by_name = names is listed
        unsure = (
            {named for named, said in drawn if named not in known and said in texts} if by_name else set(counts) - known
        )
        for named in unsure:
            counts[UNKNOWN] += counts.pop(named, 0)
        return judge(names, counts, keep, setting.get("temperature", 1))

    try:
        verdict, facts = look()
        if verdict in FAULTY:  # chance and a one-time hiccup do not repeat, and other seeds make up for a fixed one
            note = "wrong, but not with another seed in every request: chance, a fixed seed, or a stuck sampler"
            if facts["always"]:
                note = "every draw is the same token unless a seed is sent: a fixed seed, or a stuck sampler"
            try:
                verdict, facts = look(seeded=True)
                facts["seeds"] = "Other seeds in the requests did not help."
            except Refused:
                note = AGAIN
                verdict, facts = look()
                facts["seeds"] = "The server refuses a seed in the request."
            if verdict not in FAULTY:
                return result | facts | {"verdict": "unclear", "note": note}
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
                    if item["logprob"] > -100:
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


def check_names(server: Server, listed: Listed, answers: int) -> dict[str, Any]:
    wrong = [
        (named, said, times)
        for named, texts in server.texts.items()
        if contradicts(server, listed, named)
        for said, times in texts.items()
        if json.dumps(said) != named and not (named.startswith('"') and plain(json.loads(named)) == said)
    ]
    misnamed = sum(times for _, _, times in wrong)
    verdict = "WRONG" if misnamed >= LEAST_EXPECTED else "unclear" if wrong else "ok"
    result: dict[str, Any] = {"check": "logprob names", "verdict": verdict, "misnamed": misnamed, "answers": answers}
    return result | {"example": [wrong[0][0], json.dumps(wrong[0][1])]} if wrong else result


def run(server: Server, prompts: tuple[str, ...], n: int) -> dict[str, Any]:
    prompt, top, listed = prepare(server, prompts)
    checks = [check_counts(server, prompt, top)]
    settings: list[tuple[dict[str, float], int | None]] = [({"temperature": t}, None) for t in (1, 0.5, 1.5)]
    keep, min_p, top_p = cut(listed) or (None, None, None)
    # Three ways to ask for the same tokens.
    limits = {"top_k": keep, "min_p": min_p, "top_p": top_p}
    settings += [({setting: limit}, keep) for setting, limit in limits.items() if limit is not None]
    before = server.requests
    checks += [check_draws(server, prompt, listed, n, setting, kept) for setting, kept in settings]
    checks.insert(1, check_names(server, listed, server.requests - before))
    for setting, limit in limits.items():
        if limit is None:
            note = "no clear gap between the likeliest tokens; try --prompt"
            checks.append({"check": setting, "verdict": "unclear", "note": note})
    return {
        "url": server.url,
        "model": server.model,
        "prompt": prompt,
        "neutral_settings": {"temperature": 1, "top_p": 1, **server.base},
        "requests": server.requests,
        "checks": checks,
    }


def short(token: str) -> str:
    return without_key(token)[:13]  # in this order, because a part of the key would not be found


def explain(check: Mapping[str, Any]) -> tuple[str, list[str]]:
    """One line about a check, and more lines if it is wrong."""
    if "largest_change" in check:
        if check["verdict"] == "ok":
            return f"the same for 1 to {check['most']} top_logprobs, over {check['places']} tokens", []
        values = ", ".join(f"{value:.2f} with {count}" for count, value in check["values"].items())
        return "a logprob changes with the number you ask for", [f"token {check['place']}, {check['token']}: {values}"]
    if "misnamed" in check:
        if check["verdict"] == "ok":
            return "nothing contradicts the token that the logprobs name", []
        named, said = check["example"]
        return (
            f"{check['misnamed']} of {check['answers']} answers differ from the token their logprobs name",
            [f"for example, the logprobs name {named} and the answer is {said}"],
        )
    if check["verdict"] not in FAULTY and "note" in check:
        return safe(check["note"]), []
    p = check.get("p")
    fits = "" if p is None else f" (p = {p:.2g})" if p >= 1e-20 else " (p < 1e-20)"
    if check["verdict"] == "ok":
        return f"{check['draws']} draws fit the logprobs{fits}", []
    if check["verdict"] == "unclear":
        return "too few draws are tokens that the logprobs list", []
    if token := check["always"]:
        share = next((f"{t['expected']:.0%}" for t in check["tokens"] if t["token"] == token), "rare")
        return f"all {check['draws']} draws are the same token, {short(token)} (should be {share})", [
            f"{check['seeds']} A fixed seed on the server can also cause this."
        ]
    if "unlisted" in check:
        line = f"{check['unlisted']} of {check['draws']} draws are tokens that the logprobs do not list"
        line += f" (should be up to {check['limit']:.0%})"
    elif check["ruled_out"]:
        line = f"{check['ruled_out']} of {check['draws']} draws are tokens this setting rules out"
    else:
        line = f"{check['draws']} draws do not fit the logprobs{fits}"
    rows = [f"{'token':<14}{'should be':>10}{'drawn':>8}"]
    rows += [f"{short(t['token']):<14}{t['expected']:>10.0%}{t['drawn']:>8.0%}" for t in check["tokens"]]
    if check["verdict"] == "IGNORED":
        rows.append("The draws fit the request without this setting. Does the server support it?")
    else:
        rows.append("Also possible: a penalty, another default or a fixed seed on the server,")
        rows.append(f"or logprobs that move by more than {DRIFT} between requests.")
    return line, rows


def report(result: Mapping[str, Any], color: bool) -> str:
    def paint(text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if color else text

    lines = [f"{safe(result['model'])} at {safe(result['url'])}", f"prompt: {safe(result['prompt'])}", ""]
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


def seconds(text: str) -> float:
    value = float(text)
    if not 0 < value <= 86400:
        raise argparse.ArgumentTypeError("must be more than 0 and at most 86400")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="samewise",
        description="Does your LLM server sample the way you asked? "
        "A run sends 1,822 to 3,622 requests. Do not use it on a server that bills you for them.",
    )
    parser.add_argument("url", help="address of the server, for example http://127.0.0.1:8080")
    parser.add_argument("--model", help="default: the first one the server lists")
    parser.add_argument("--prompt", help="ask this instead of the built-in prompts")
    parser.add_argument("--draws", type=draws, default=300, help="requests for each setting (default: 300)")
    parser.add_argument("--timeout", type=seconds, default=120, help="seconds for one request (default: 120)")
    parser.add_argument("--remote", action="store_true", help="allow a public address, which may cost money")
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    try:
        url = args.url if "://" in args.url else f"http://{args.url}"
        if not is_near(host_of(url)) and not args.remote:
            # 22 to prepare, and 6 settings with 1 or 2 sets of draws. Servers that refuse a setting get a few more.
            raise Unusable(
                f"this is a public address, and a run sends {22 + 6 * args.draws} to {22 + 12 * args.draws} requests, "
                "which may cost money; add --remote if that is what you want"
            )
        server = Server(url, args.model, args.timeout)
        result = run(server, (args.prompt,) if args.prompt else PROMPTS, args.draws)
        color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
        print(without_key(json.dumps(result, indent=2) if args.json else report(result, color)))
    except (Unusable, Refused) as error:
        print(without_key(f"samewise: {safe(error)}"), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception as error:  # exit code 1 means a fault in the server, so a fault in here must not use it
        print(without_key(f"samewise: unexpected {type(error).__name__}: {safe(error)}"), file=sys.stderr)
        return 2
    verdicts = {check["verdict"] for check in result["checks"]}
    if verdicts & set(FAULTY):
        return 1 if "WRONG" in verdicts else 3
    # The two logprob checks say nothing about sampling, so they are not enough for a 0.
    return 0 if any(c["verdict"] == "ok" and not c["check"].startswith("logprob") for c in result["checks"]) else 2
