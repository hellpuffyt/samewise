"""What the draws should look like, and how surprising the real ones are."""

import math
from collections.abc import Mapping, Sequence

Listed = Sequence[tuple[str, float]]  # name and probability of each listed token, likeliest first
LEAST_EXPECTED = 5  # the usual lower limit for a chi-square cell


def at_temperature(listed: Listed, temperature: float) -> dict[str, float]:
    """Shares after a temperature, among these tokens only.

    The tokens the server did not list are unknown, but the ratios between listed ones do not depend on them.
    Two tokens can have one name. Each has its own weight, and only then can the weights be added.
    """
    top = max(p for _, p in listed)
    weights: dict[str, float] = {}
    for name, p in listed:
        weights[name] = weights.get(name, 0) + (p / top) ** (1 / temperature)
    total = sum(weights.values())
    return {name: w / total for name, w in weights.items()}


def chi2_tail(x: float, df: int) -> float:
    """Chance that a chi-square variable with df degrees of freedom exceeds x."""
    half = x / 2
    a, tail = (1.0, math.exp(-half)) if df % 2 == 0 else (0.5, math.erfc(math.sqrt(half)))
    while a < df / 2 and half > 0:
        tail += math.exp(a * math.log(half) - half - math.lgamma(a + 1))
        a += 1
    return min(tail, 1.0)


def fit(shares: Mapping[str, float], counts: Mapping[str, int]) -> float | None:
    """p-value of the counts under these shares, or None if there are too few draws to say anything."""
    n = sum(counts.get(token, 0) for token in shares)
    cells: list[list[float]] = []
    pooled = [0.0, 0.0]
    for token, share in sorted(shares.items(), key=lambda item: -item[1]):
        cell = [share * n, counts.get(token, 0)]
        if cell[0] >= LEAST_EXPECTED:
            cells.append(cell)
        else:
            pooled = [pooled[0] + cell[0], pooled[1] + cell[1]]
    if pooled[0] >= LEAST_EXPECTED or not cells:
        cells.append(pooled)
    else:
        cells[-1] = [cells[-1][0] + pooled[0], cells[-1][1] + pooled[1]]
    if len(cells) < 2:
        return None
    return chi2_tail(sum((seen - want) ** 2 / want for want, seen in cells), len(cells) - 1)


def cut(listed: Listed) -> tuple[int, float | None, float | None] | None:
    """How many of the likeliest tokens to keep, and the min_p and the top_p that ask for them, if any do.

    A correct server must make the cut in the same place although each logprob can be off, in the reference and
    in every draw, within a band of 0.1 (DRIFT). A ratio of two tokens then moves by up to 0.2, so:
    - top_k needs a ratio of exp(0.2) = 1.22 between the last token kept and the next one.
    - min_p lies in the middle of that gap and compares both with the first token, so it needs exp(0.4) = 1.49.
    - The sum for top_p moves by up to 0.05. Also, a server may drop unlikely tokens first, by a default of its
      own, and scale up the rest. At most, only the listed tokens remain. top_p has to work before and after that.
    """
    ranked = [p for _, p in listed]
    total = min(sum(ranked), 1.0)
    cuts = []
    for keep in range(2, min(6, len(ranked))):
        low, high = sum(ranked[: keep - 1]) / total, sum(ranked[:keep])
        ratio = ranked[keep - 1] / ranked[keep]
        if ratio >= 1.25 and high <= 0.95:
            min_p = round(math.sqrt(ranked[keep - 1] * ranked[keep]) / ranked[0], 3) if ratio >= 1.5 else None
            top_p = round((low + high) / 2, 3) if high - low >= 0.1 else None
            cuts.append(((min_p is not None) + (top_p is not None), high - low, (keep, min_p, top_p)))
    return max(cuts)[2] if cuts else None
