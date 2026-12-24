"""A server with known odds and faults that can be switched on.

python tests/faulty_server.py 8099 ignores_top_k
"""

import json
import math
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# token text, bytes, logit. Two tokens are the two halves of one character: same text, other bytes.
VOCABULARY = [
    ("The", None, 2.2),
    (" sun", None, 1.6),
    ("A", None, 0.4),
    ("\ufffd", [0xF0, 0x9F], 0.1),
    ("\ufffd", [0x8C, 0x9E], 0.0),
    ('"', None, -0.2),
    ("\u001b[31m", None, -0.4),
    *((f"w{i}", None, -0.6 - 0.12 * i) for i in range(60)),
]
FAULTS = {
    "same_token_every_time",
    "ignores_temperature",
    "inverts_temperature",
    "ignores_top_k",
    "top_k_off_by_one",
    "ignores_top_p",
    "top_p_drops_the_last",
    "ignores_min_p",
    "repeats_the_prompt_penalty",
    "logprobs_depend_on_count",
    "names_the_likeliest_token",
    "names_the_likeliest_token_in_raw_bytes",
    "draws_any_token",
}
UNCLEAR = {
    "starts_from_its_seed_and_drifts",
    "starts_every_request_from_its_seed",
    "often_stops_at_once",
    "always_thinks_first",
    "no_logprobs",
    "not_a_number",
    "redirects",
}
HARMLESS = {
    "correct",
    "logprobs_after_sampling",
    "temperature_first",
    "drift",
    "unsorted",
    "strict_openai",
    "lists_only_10",
    "minus_one_is_off",
    "near_tie_at_the_top",
    "drops_unlikely_tokens_first",
    "two_tokens_with_one_text",
    "raw_token_names",
    "trims_the_answer",
    "hangs_up_instead_of_400",
}
# Correct too, but some checks cannot be decided, so they may say "unclear".
AMBIGUOUS = {
    "two_likely_tokens_with_one_text",
    "half_characters_without_bytes",
    "raw_byte_names",
    "names_by_number",
    "names_by_byte_value",
    "gap_just_wide_enough",
}
# Odds that start with these. The rest is shared out evenly.
SHAPES = {
    "drops_unlikely_tokens_first": [0.30, 0.25],
    "two_likely_tokens_with_one_text": [0.20, 0.18, 0.20, 0.10, 0.05],
    "half_characters_without_bytes": [0.12, 0.30, 0.10, 0.10, 0.08],
    "raw_byte_names": [0.30, 0.20, 0.08],
    "names_the_likeliest_token_in_raw_bytes": [0.30, 0.20, 0.08],
    "gap_just_wide_enough": [0.30, 0.20, 0.155],
}
RAW_BYTES = {"raw_byte_names", "names_the_likeliest_token_in_raw_bytes"}
E_ACUTE = "\u00c9"


def softmax(logits):
    top = max(logits.values())
    weights = {i: math.exp(v - top) for i, v in logits.items()}
    total = sum(weights.values())
    return {i: w / total for i, w in weights.items()}


BETWEEN = softmax({i: v for i, (_, _, v) in enumerate(VOCABULARY)})[0]


class Model:
    def __init__(self, behavior="correct", seed=1):
        assert behavior in FAULTS | HARMLESS | AMBIGUOUS | UNCLEAR, behavior
        self.behavior = behavior
        self.random = random.Random(seed)  # one draw per request under the lock, so every run is the same
        self.lock = threading.Lock()

    def filters(self, logits, body):
        does = self.behavior
        ranked = sorted(logits, key=lambda i: -logits[i])
        probs = softmax(logits)
        top_k, top_p, min_p = int(body.get("top_k", 0)), body.get("top_p", 1), body.get("min_p", 0)
        if top_k > 0 and does != "ignores_top_k":
            ranked = ranked[: top_k + (does == "top_k_off_by_one")]
        if top_p < 1 and does != "ignores_top_p":
            total, kept = 0.0, []
            for i in ranked:
                total += probs[i]
                if total >= top_p and does == "top_p_drops_the_last" and kept:
                    break
                kept.append(i)
                if total >= top_p:
                    break
            ranked = kept
        if min_p > 0 and does != "ignores_min_p":
            ranked = [i for i in ranked if probs[i] >= min_p * probs[ranked[0]]]
        return {i: logits[i] for i in ranked}

    def token(self, body, place):
        does = self.behavior
        # Every place has the same odds in another order, so that greedy text is not one token repeated.
        logits = {(i + 3 * place) % len(VOCABULARY): v for i, (_, _, v) in enumerate(VOCABULARY)}
        if does == "near_tie_at_the_top":
            first, second = sorted(logits, key=lambda i: -logits[i])[:2]
            logits[second] = logits[first] - 0.001
        if does in ("drift", "near_tie_at_the_top", "starts_from_its_seed_and_drifts"):
            logits = {i: v + self.random.uniform(-0.03, 0.03) for i, v in logits.items()}
        if few := SHAPES.get(does):
            rest = len(logits) - len(few)
            few = few + [(1 - sum(few)) / rest] * rest
            logits = {i: math.log(p) for i, p in zip(logits, few, strict=True)}
        if does == "gap_just_wide_enough":  # each request moves within a band of 0.1, which is what DRIFT allows
            logits = {i: v + self.random.uniform(-0.05, 0.05) for i, v in logits.items()}
        if does == "always_thinks_first":
            logits[0] = 20
        raw = softmax(logits)
        if does == "drops_unlikely_tokens_first":  # Ollama does this, with a top_k of 40 that it does not mention
            logits = {i: logits[i] for i in sorted(logits, key=lambda i: -logits[i])[:20]}
        temperature = body.get("temperature", 1)
        if does == "ignores_temperature" and temperature:
            temperature = 1
        if does == "inverts_temperature" and temperature:
            temperature = 1 / temperature
        if does == "repeats_the_prompt_penalty":
            logits[(0 + 3 * place) % len(VOCABULARY)] -= 1.0
        if temperature == 0:
            pick = max(logits, key=lambda i: logits[i])
            final = raw
        else:
            if does == "temperature_first":
                logits = self.filters({i: v / temperature for i, v in logits.items()}, body)
            else:
                logits = {i: v / temperature for i, v in self.filters(logits, body).items()}
            final = softmax(logits)
            draw = 0.5 if does == "same_token_every_time" else self.random.random()
            if does.startswith("starts_"):
                # The drifting one starts between the first two tokens, so that drift moves it from one to the other.
                fixed = random.Random(7).random() if does == "starts_every_request_from_its_seed" else BETWEEN
                draw = random.Random(body["seed"]).random() if "seed" in body else fixed
            if does == "draws_any_token":
                final = dict.fromkeys(final, 1 / len(final))
            for pick, p in final.items():  # noqa: B007
                draw -= p
                if draw <= 0:
                    break
        shown = final if does == "logprobs_after_sampling" and temperature else raw
        listed = sorted(shown, key=lambda i: -shown[i])[: body["top_logprobs"]]
        if does == "logprobs_depend_on_count":
            total = sum(shown[i] for i in listed)
            shown = {i: p / total for i, p in shown.items()}
        if does == "unsorted":
            self.random.shuffle(listed)

        def entry(i):
            text, raw_bytes, _ = VOCABULARY[i]
            if does == "two_tokens_with_one_text" and i == 9:
                text = VOCABULARY[2][0]
            if does == "two_likely_tokens_with_one_text" and i == 1:
                text = VOCABULARY[0][0]
            if does == "half_characters_without_bytes" and i in (0, 2):
                text = "\ufffd"
            if does in RAW_BYTES and i == 1:
                text = E_ACUTE
            name = text
            if does in RAW_BYTES and i == 1:
                name = "\u00c3\u012b"  # the two bytes of the letter, as GPT-2 style vocabularies write them
            if does == "names_by_number":
                name = f"token_id:{i}"
            if does == "names_by_byte_value" and text == "\ufffd":
                name = f"<0x{raw_bytes[0]:02X}>"
            if does == "raw_token_names":
                name = text.replace(" ", "\u0120")
            no_bytes = does in RAW_BYTES | {"half_characters_without_bytes", "names_by_number"}
            return {
                "token": name,
                "bytes": None if no_bytes else raw_bytes or list(text.encode()),
                "logprob": min(0.0, math.log(shown[i])),
                "text": text,
            }

        text = entry(pick)["text"]
        if does.startswith("names_the_likeliest_token"):  # mlx_lm.server 0.32.2 does this
            pick = max(raw, key=lambda i: raw[i])
        return entry(pick) | {"top_logprobs": [entry(i) for i in listed], "text": text}

    def refusal(self, body):
        if self.behavior == "strict_openai" and {"top_k", "min_p", "repetition_penalty", "repeat_penalty"} & set(body):
            return "unknown field"
        if self.behavior == "lists_only_10" and body["top_logprobs"] > 10:
            return "top_logprobs must be at most 10"
        if self.behavior == "hangs_up_instead_of_400" and body["top_logprobs"] > 11:
            return "hang up"
        if self.behavior == "minus_one_is_off" and (body.get("top_k") == 0 or "repeat_penalty" in body):
            return "top_k must be -1 or positive"
        return None

    def answer(self, body):
        if self.behavior == "no_logprobs":
            return None
        with self.lock:
            if self.behavior == "often_stops_at_once" and body["top_logprobs"] == 1 and self.random.random() < 0.1:
                return []
            if self.behavior == "not_a_number":
                return [self.token(body, 0) | {"logprob": math.nan}]
            return [self.token(body, place) for place in range(body["max_tokens"])]


def serve(behavior="correct", port=0):
    model = Model(behavior)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value):
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200, {"data": [{"id": "known-odds"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if model.behavior == "redirects":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:9/")
                self.end_headers()
                return None
            problem = model.refusal(body)
            if problem == "hang up":
                self.close_connection = True
                return None
            if problem:
                return self.reply(400, {"error": problem})
            entries = model.answer(body)
            text = "".join(entry["text"] for entry in entries or [])
            if model.behavior == "trims_the_answer":
                text = text.strip()
            return self.reply(200, {"choices": [{"message": {"content": text}, "logprobs": {"content": entries}}]})

        def log_message(self, *args):
            pass

    class Quick(ThreadingHTTPServer):
        request_queue_size = 64
        daemon_threads = True

    server = Quick(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    running = serve(sys.argv[2] if len(sys.argv) > 2 else "correct", int(sys.argv[1]))
    print(f"http://127.0.0.1:{running.server_port}", flush=True)
    threading.Event().wait()
