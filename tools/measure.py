"""How often is a correct server accused, and how small a fault is still found?

python tools/measure.py

Draws from the known odds of tests/faulty_server.py, without a server and with fixed seeds, and lets
samewise judge the draws. Prints the numbers in docs/method.md. Takes some seconds.
"""

import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from faulty_server import VOCABULARY, Model, softmax

from samewise.cli import DRIFT, judge
from samewise.stats import cut

LOGITS = {i: logit for i, (_, _, logit) in enumerate(VOCABULARY)}
LISTED = 20


def reported(rng, setting, keep, runs, n, factor=1.0, drift=0.0):
    """In how many runs samewise reports the setting: two looks in a row must say WRONG."""
    temperature = setting.get("temperature", 1)
    final = softmax({i: v / (temperature * factor) for i, v in Model().filters(LOGITS, setting).items()})
    names, weights = [str(i) for i in final], list(final.values())
    count = 0
    for _ in range(runs):
        # The reference differs from the odds of the draws, as on a real server, and both looks share it.
        seen = softmax({i: v + rng.uniform(-drift, drift) for i, v in LOGITS.items()})
        reference = {str(i): seen[i] for i in sorted(seen, key=lambda i: -seen[i])[:LISTED]}
        count += all(
            judge(reference, Counter(rng.choices(names, weights, k=n)), keep, temperature)[0] == "WRONG"
            for _ in range(2)
        )
    return count


def main():
    rng = random.Random(20261224)
    odds = softmax(LOGITS)
    ranked = sorted(odds.values(), reverse=True)
    keep, top_p = cut({str(i): odds[i] for i in range(LISTED)})
    min_p = round(math.sqrt(ranked[keep - 1] * ranked[keep]) / ranked[0], 3)
    settings = [({"temperature": t}, None) for t in (1, 0.5, 1.5)]
    settings += [({"top_k": keep}, keep), ({"min_p": min_p}, keep), ({"top_p": top_p}, keep)]
    print("A correct server: runs in which each setting is wrongly reported")
    for n, runs in ((300, 5000), (1000, 2000), (3000, 500)):
        for drift in (0.0, DRIFT / 2, DRIFT):
            counts = [reported(rng, setting, k, runs, n, drift=drift) for setting, k in settings]
            names = (" ".join(f"{k}={v:g}" for k, v in s.items()) for s, _ in settings)
            cells = ", ".join(f"{name}: {c}" for name, c in zip(names, counts, strict=True))
            print(f"  {n} draws, logprobs off by up to {drift:.2f}: {cells} (of {runs})")
    print("Another temperature used than the one asked for: share of runs that report it")
    for asked, used in ((0.5, 0.55), (0.5, 0.6), (0.5, 0.65), (0.5, 0.75), (0.5, 1), (1.5, 1)):
        cells = ", ".join(
            f"{reported(rng, {'temperature': asked}, None, 300, n, factor=used / asked) / 300:.1%} with {n} draws"
            for n in (300, 1000)
        )
        print(f"  asked {asked}, used {used}: {cells}")


if __name__ == "__main__":
    main()
