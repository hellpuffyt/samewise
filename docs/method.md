# Method

## What is compared

The server lists the likeliest first tokens with their logprobs, at temperature 1 with all filters off. For a
temperature T, the share of token *i* among the listed ones is `p_i^(1/T)`, divided by the sum of these. That
needs no knowledge of the unlisted tokens: their total weight at T is unknown, but it does not change the ratios
between listed ones. Draws of unlisted tokens are left out of that comparison.
At temperature 1 their share is known, so more of them than the logprobs leave room for, with 0.1 allowed, is `WRONG`.
Fewer is not, because servers drop unlikely tokens. Under `top_k`, `min_p` and `top_p` they count as ruled out.

A chi-square test compares shares and counts. Tokens with fewer than 5 expected draws are put together.

## What would make a correct server look wrong

| Trap | What samewise does |
|---|---|
| Logprobs can be from before or after temperature and filters. Ollama's are [from before](https://github.com/ollama/ollama/issues/16196). | Takes the reference with everything off, where both are equal. |
| Engines apply temperature and `top_p` in different orders, with different results. | Tests `top_p`, `top_k` and `min_p` at temperature 1 only, where the order has no effect. |
| The same request gets slightly different logprobs each time, depending on cache and batch. In 251 identical requests to llama-server for each of the four prompts, alone and four at a time, a listed token moved by up to 0.06. | Allows each logprob to move within a band of 0.1, in the reference and in every draw. The ratio of two tokens then moves by up to 0.2, so `top_k` and `top_p` cut only where the next token is at least 1.25 times less likely (exp 0.2 = 1.22). `min_p` compares two tokens with the first one and needs 1.5 (exp 0.4 = 1.49). |
| A server drops unlikely tokens first and scales up the rest. Ollama does, with a default `top_k` of 40. The same `top_p` then keeps fewer tokens. | Chooses a `top_p` that means the same before and after, or says `unclear`. |
| Two tokens can have the same text. | Applies the temperature to each one and adds up the results. If such a pair is on both sides of a cut, it is left out. If too little is left, the check is `unclear`. |
| Some servers write token names in another way than the text: `Ġ` for a space, `Ãī` for `É`, `<0xF0>`, or `token_id:15043`. | Compares names with names. `logprob names` is `WRONG` only on proof: one name came with several texts, or the text is the name of another listed token. |
| One fixed seed on the server makes every draw the same token. | Repeats such a check with another seed in every request. If the draws then fit, it is `unclear`: that server and one with a stuck sampler look the same from outside. |
| Chance, or a fixed seed together with logprobs that move. | Reports only what two separate sets of 300 draws both show at p < 0.001, or with 5 or more ruled-out draws. In the second set every request has another seed, unless the server refuses seeds. |

One such trap is left. Two tokens can have the same text, one listed and the other just below the end of the list. Draws
of the second then count for the first, and a correct server can be accused. In a reviewer's simulation, where the
server listed only 5 tokens and the two had odds of 9% and 8.5%, that happened in 51 of 100 runs; with 5% and 2% in none.

## Measured error rates

`python tools/measure.py` prints these, in a few minutes, or only the parts you name. It draws from known odds with
fixed seeds. "Band 0.1" means
that every logprob moves at random within 0.1, separately for the reference and for each draw.

Runs in which a correct server was reported, over all of `temperature` 1, 0.5 and 1.5, `top_k`, `min_p` and `top_p`:

| Odds | Band | Draws | Reported | Runs for each setting |
|---|---|---|---|---|
| Wide gaps | 0 | 300 | 0 | 5000 |
| Wide gaps | 0 | 1000 | 0 | 2000 |
| Wide gaps | 0.1 | 300 | 0 | 200 |
| Wide gaps | 0.1 | 1000 | 0 | 60 |
| Every usable gap 1.27 to 1.32 | 0.1 | 300 | 0 | 200, `min_p` not tested |
| Every usable gap 1.27 to 1.32 | 0.1 | 1000 | 0 | 60, `min_p` not tested |
| One gap of 1.52 | 0.1 | 300 | 0 | 200, `min_p` 105 |
| One gap of 1.52 | 0.1 | 1000 | 0 | 60, `min_p` 39 |
| Wide gaps | 0.1 | 3000 | 0 | 60 |

No case in 200 runs still allows a rate of about 1.5%, none in 105 about 3%, and none in 39 about 7%. `--draws` stops
at 1000 as a precaution: with more draws, rounding differences themselves become significant. A server whose logprobs move by more than 0.1 can be accused.
That includes a steady shift between the single reference request and the draws, which run four at a time: at the
default 300 draws a shift of 0.125 is too small to matter, at 1000 it can be enough.

Runs in which a wrong temperature was found, of 300, without movement. "Flat" are the odds from above with every usable
gap 1.27 to 1.32, where the likeliest of seven first words has 29%:

| Asked | Used | Wide, 300 draws | Wide, 1000 | Flat, 300 draws | Flat, 1000 |
|---|---|---|---|---|---|
| 0.5 | 0.55 | 1.7% | 25.7% | 0% | 1.3% |
| 0.5 | 0.6 | 50.3% | 100% | 1.0% | 49.7% |
| 0.5 | 0.65 | 96.7% | 100% | 16.7% | 98.3% |
| 0.5 | 0.75 | 100% | 100% | 80.7% | 100% |
| 0.5 | 1 (ignored) | 100% | 100% | 100% | 100% |
| 1.5 | 1 (ignored) | 96.0% | 100% | 1.3% | 81.7% |

Other odds give other figures. A reviewer's simulation found 0.6 in 7% to 15% of runs with three other sets.

On a real server, 20 runs in a row against llama-server (Qwen2.5 0.5B, 4-bit) gave 160 checks, all `ok`.

## Verdicts

- `ok`: the draws fit. It does not prove that the setting is right to the last digit.
- `IGNORED`: the draws fit the request without the setting, twice in a row. The server may never have promised to
  support it.
- `WRONG`: wrong twice in a row, and not explained by leaving the setting out. It can still have an innocent cause: a
  penalty or another default of the server that samewise cannot switch off bends the odds, and the setting that is
  then named need not be the one at fault.
- `unclear`: not tested, or the evidence can be read in two ways. Too few draws were listed tokens, there was no clear
  gap to cut in, only 1 to 4 draws were ruled out, or the first set of draws was wrong and the second was not.
- `refused`: the server answered with an error to this setting. That is honest behaviour, so it is not `WRONG`.
