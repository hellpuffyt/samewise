# Method

## What is compared

The server lists the likeliest first tokens with their logprobs, at temperature 1 with all filters off. For a
temperature T, the share of token *i* among the listed ones is `p_i^(1/T)`, divided by the sum of these. That
needs no knowledge of the unlisted tokens: their total weight at T is unknown, but it does not change the ratios
between listed ones. Draws of unlisted tokens are left out of the comparison.

A chi-square test compares shares and counts. Tokens with fewer than 5 expected draws are put together.

## What would make a correct server look wrong

| Trap | What samewise does |
|---|---|
| Logprobs can be from before or after temperature and filters. Ollama's are [from before](https://github.com/ollama/ollama/issues/16196). | Takes the reference with everything off, where both are equal. |
| Engines apply temperature and `top_p` in different orders, with different results. | Tests `top_p`, `top_k` and `min_p` at temperature 1 only, where the order has no effect. |
| The same request gets slightly different logprobs each time, depending on cache and batch. In 251 identical requests to llama-server for each of the four prompts, alone and four at a time, a listed token moved by up to 0.06. | Allows 0.1. Cuts only where the next token is at least 1.25 times less likely. |
| A server drops unlikely tokens first and scales up the rest. Ollama does, with a default `top_k` of 40. The same `top_p` then keeps fewer tokens. | Chooses a `top_p` that means the same before and after, or says `unclear`. |
| Two tokens can have the same text. | Adds up their odds. For `logprob values` it compares the likelier one. |
| Some servers leave `Ġ` or `▁` in token names, or trim the answer. | Ignores these when it compares a name with the text. |
| Chance. | Reports only what two separate sets of 300 draws both show at p < 0.001. |

## Measured error rates

`python tools/measure.py` prints these. It draws from the known odds of the test server with fixed seeds.
"Off by" means that each logprob in the reference is wrong by a random amount up to that size.

Runs in which a correct server was accused:

| Draws | Off by | temperature 1 | 0.5 | 1.5 | top_k | min_p | top_p | of |
|---|---|---|---|---|---|---|---|---|
| 300 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5000 |
| 300 | 0.05 | 0 | 0 | 0 | 0 | 0 | 0 | 5000 |
| 300 | 0.10 | 0 | 4 | 0 | 3 | 0 | 1 | 5000 |
| 1000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2000 |
| 1000 | 0.05 | 0 | 0 | 0 | 0 | 0 | 0 | 2000 |
| 1000 | 0.10 | 0 | 70 | 0 | 5 | 7 | 8 | 2000 |
| 3000 | 0.10 | 2 | 129 | 0 | 50 | 57 | 48 | 500 |

More draws are therefore not always better: at 3000, rounding differences themselves become significant. That is
why `--draws` stops at 1000.

Runs in which a wrong temperature was found, of 300:

| Asked | Used | 300 draws | 1000 draws |
|---|---|---|---|
| 0.5 | 0.55 | 0.3% | 24.3% |
| 0.5 | 0.6 | 58.3% | 100% |
| 0.5 | 0.65 | 99.0% | 100% |
| 0.5 | 0.75 | 100% | 100% |
| 0.5 | 1 (ignored) | 100% | 100% |
| 1.5 | 1 (ignored) | 98.0% | 100% |

These numbers are for one set of odds. A prompt with one very likely first word gives less.

On a real server, 20 runs in a row against llama-server (Qwen2.5 0.5B, 4-bit) gave 160 checks, all `ok`.

## Verdicts

- `ok`: the draws fit. It does not prove that the setting is right to the last digit.
- `WRONG`: wrong twice in a row.
- `unclear`: not tested. Too few draws were listed tokens, there was no clear gap to cut in, or the first set of
  draws was wrong and the second was not.
- `refused`: the server answered with an error to this setting. That is honest behaviour, so it is not `WRONG`.
