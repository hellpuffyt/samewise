"""How often is a correct server accused, and how small a fault is still found?

python tools/measure.py        # everything
python tools/measure.py 0 9    # only these of the 11 parts

Draws from the known odds of tests/faulty_server.py, without a server and with fixed seeds, and lets
samewise judge the draws. Prints the numbers in docs/method.md. Takes a few
minutes.
"""

import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from faulty_server import VOCABULARY, Model, softmax

from samewise.cli import DRIFT, FAULTY, judge
from samewise.stats import cut

WIDE = [logit for _, _, logit in VOCABULARY]
# Gaps just over what samewise accepts for top_k and top_p, and for min_p.
TIGHT = [math.log(p) for p in (0.29, 0.21, 0.165, 0.125, 0.095, 0.072, 0.043)]
TIGHT_MIN_P = [math.log(p) for p in (0.30, 0.22, 0.145, 0.12, 0.10, 0.08, 0.035)]
LISTED = 20


def moved(rng, logits, band):
    return softmax({i: v + rng.uniform(-band / 2, band / 2) for i, v in enumerate(logits)})


def look(rng, logits, listed, setting, keep, n, factor, band):
    """One look: n draws, each from odds that moved on their own."""
    server, temperature = Model(), setting.get("temperature", 1)

    def shares():
        odds = {i: math.log(p) for i, p in moved(rng, logits, band).items()}
        return softmax({i: v / (temperature * factor) for i, v in server.filters(odds, setting).items()})

    if band:
        drawn = [rng.choices(list(s), s.values())[0] for s in (shares() for _ in range(n))]
    else:
        fixed = shares()
        drawn = rng.choices(list(fixed), fixed.values(), k=n)
    return judge(listed, Counter(str(i) for i in drawn), keep, temperature)[0] in FAULTY


def reported(rng, logits, pick, runs, n, factor=1.0, band=0.0):
    """In how many runs samewise reports a setting: two looks in a row say so. Both share one reference."""
    count = tested = 0
    for _ in range(runs):
        odds = moved(rng, logits, band)
        listed = [(str(i), odds[i]) for i in sorted(odds, key=lambda i: -odds[i])[:LISTED]]
        keep, *limits = cut(listed) or (None, None, None)
        settings = {"top_k": keep, "min_p": limits[0], "top_p": limits[1]}
        setting = pick if isinstance(pick, dict) else {pick: settings[pick]}
        if None in setting.values():
            continue
        tested += 1
        kept = None if isinstance(pick, dict) else keep
        count += all(look(rng, logits, listed, setting, kept, n, factor, band) for _ in range(2))
    return count, tested


def main():
    rows = [("wide gaps", WIDE, 0.0, 300, 5000), ("wide gaps", WIDE, 0.0, 1000, 2000)]
    for name, logits in (("wide gaps", WIDE), ("tight gaps", TIGHT), ("tight gaps for min_p", TIGHT_MIN_P)):
        rows += [(name, logits, DRIFT, 300, 200), (name, logits, DRIFT, 1000, 60)]
    rows.append(("wide gaps", WIDE, DRIFT, 3000, 60))  # more than --draws allows
    parts = [(correct_server, *row) for row in rows]
    parts += [(wrong_temperature, "wide gaps", WIDE), (wrong_temperature, "tight gaps", TIGHT)]
    print("correct: runs in which each setting is wrongly reported, of the runs that test it")
    print("asked, used: share of runs that report the wrong temperature")
    for part in [int(word) for word in sys.argv[1:]] or range(len(parts)):
        measure, *what = parts[part]
        measure(random.Random(20261224 + part), *what)


def correct_server(rng, name, logits, band, n, runs):
    cells = []
    for pick in ({"temperature": 1}, {"temperature": 0.5}, {"temperature": 1.5}, "top_k", "min_p", "top_p"):
        count, tested = reported(rng, logits, pick, runs, n, band=band)
        label = pick if isinstance(pick, str) else f"temperature={pick['temperature']:g}"
        cells.append(f"{label} {count}/{tested}" if tested else f"{label} not tested")
    print(f"  correct, {name}, band {band:.1f}, {n} draws: {', '.join(cells)}", flush=True)


def wrong_temperature(rng, name, logits):
    for asked, used in ((0.5, 0.55), (0.5, 0.6), (0.5, 0.65), (0.5, 0.75), (0.5, 1), (1.5, 1)):
        cells = ", ".join(
            f"{reported(rng, logits, {'temperature': asked}, 300, n, factor=used / asked)[0] / 300:.1%} with {n} draws"
            for n in (300, 1000)
        )
        print(f"  {name}, asked {asked}, used {used}: {cells}")


if __name__ == "__main__":
    main()
