"""What the draws should look like, and how surprising the real ones are."""

import math
from collections.abc import Mapping

LEAST_EXPECTED = 5  # the usual lower limit for a chi-square cell


def at_temperature(probs: Mapping[str, float], temperature: float) -> dict[str, float]:
    """Shares after a temperature, among these tokens only.

    The tokens the server did not list are unknown, but the ratios between listed ones do not depend on them.
    """
    top = max(probs.values())
    weights = {token: (p / top) ** (1 / temperature) for token, p in probs.items()}
    total = sum(weights.values())
    return {token: w / total for token, w in weights.items()}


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


def cut(probs: Mapping[str, float]) -> tuple[int, float | None] | None:
    """How many of the likeliest tokens to keep, and the top_p that asks for them, if one does.

    The cut has to be clear enough that every correct server makes it in the same place:
    - Rounding moves logprobs a little between requests, so it is never between near-equal tokens.
    - A server may drop unlikely tokens first, by a default of its own, and scale up the rest. The largest
      possible effect is that only the listed tokens remain, so top_p is chosen to work before and after that.
    """
    ranked = sorted(probs.values(), reverse=True)
    listed = min(sum(ranked), 1.0)
    cuts = []
    for keep in range(2, min(6, len(ranked))):
        low, high = sum(ranked[: keep - 1]) / listed, sum(ranked[:keep])
        if ranked[keep - 1] >= 1.25 * ranked[keep] and high <= 0.95:
            cuts.append((high - low, keep, round((low + high) / 2, 3)))
    if not cuts:
        return None
    room, keep, top_p = max(cuts)
    return keep, top_p if room >= 0.08 else None
