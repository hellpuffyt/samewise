# samewise

You send `top_k`, `min_p` or `temperature` to your local LLM server, it answers 200, and nothing tells you
whether it used them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ollama-dark.png">
  <img src="docs/images/ollama-light.png" width="720" alt="samewise run against Ollama. Temperature 1, 0.5 and 1.5 and top_p are ok. top_k=2 is WRONG: 102 of 300 draws are tokens this setting rules out. min_p=0.265 is WRONG: 115 of 300 draws. Both say: it looks ignored, the draws fit the request without it.">
</picture>

That is Ollama 0.40.8. Its OpenAI-compatible endpoint does not list `top_k` and `min_p` among its
[supported fields](https://docs.ollama.com/api/openai-compatibility), but it accepts them without an error.
llama-server passes all eight checks with the same model file.

samewise asks a running server for a few hundred first words and compares them with the server's own
logprobs. It needs no reference model, no extra GPU and no second server.

## Install

You need Python 3.10 or later on macOS or Linux. Windows is not tested. There are no other dependencies. The package is not on PyPI.

```sh
git clone https://github.com/hellpuffyt/samewise.git
cd samewise
python3 -m venv .venv
. .venv/bin/activate
pip install .
```

## 60-second example

No model at hand? The tests bring a small server with known odds and faults you can switch on. This one
ignores `top_k`:

```sh
python tests/faulty_server.py 8099 ignores_top_k &
sleep 1
samewise http://127.0.0.1:8099
kill %1
```

Then try your own server. It must speak `/v1/chat/completions` and return `logprobs`:

```sh
samewise http://127.0.0.1:8080     # llama-server, mlx_lm.server
samewise http://127.0.0.1:11434    # Ollama
```

A run sends about 1,800 requests of one token each, and up to 3,600 if it has to look twice. With a 0.5B model
on a busy laptop that took 19 to 28 seconds. **Do not point it at an API that bills you per request.**

| Option | Meaning |
|---|---|
| `--model NAME` | Default: the first model the server lists. |
| `--prompt TEXT` | Use this instead of the four built-in prompts. |
| `--draws N` | Requests for each setting, 100 to 1000. The default is 300. |
| `--timeout SECONDS` | For one request. The default is 120. |
| `--json` | One JSON object with every number. |

If the server wants a key, put it in the environment variable `SAMEWISE_API_KEY`.

| Exit code | Meaning |
|---|---|
| 0 | Nothing wrong was found. Read the lines that say `unclear` or `refused`: those were not tested. |
| 1 | At least one check is `WRONG`. |
| 2 | No verdict: no server, no logprobs, or a model that always starts with the same word. |

### What it checks

| Check | What must hold |
|---|---|
| `temperature` 1, 0.5, 1.5 | The draws have the shares that the logprobs give at that temperature. |
| `top_k`, `min_p`, `top_p` | No draw is a token that the setting rules out, and the rest have the right shares. |
| `logprob names` | The token named in the logprobs is the one in the answer. |
| `logprob values` | A token's logprob is the same whether you ask for 1, 5 or 20 alternatives. |

This is mlx-lm 0.31.3, which had a [reported bug](https://github.com/ml-explore/mlx-lm/issues/1675): its sampler
never advanced, so each kind of request got the same word every time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/frozen-dark.png">
  <img src="docs/images/frozen-light.png" width="771" alt="samewise run against mlx-lm 0.31.3. Temperature 1, 0.5 and 1.5, top_k and min_p are all WRONG: all 300 draws are the same token. Logprob names is WRONG too: 600 of 3000 answers differ from the token their logprobs name. top_p is unclear.">
</picture>

In mlx-lm 0.32.2 the sampler passes. `logprob names` still fails there: with `top_logprobs`, the server names the
likeliest token as the chosen one, whatever it drew.

And this is a server with nothing wrong, llama-server:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/correct-dark.png">
  <img src="docs/images/correct-light.png" width="669" alt="samewise run against llama-server: 8 ok, 1822 requests.">
</picture>

## How it works

1. It asks for the first token's logprobs with every setting switched off. Most servers report logprobs from
   before temperature and filters, some from after. With everything off, both are the same.
2. It changes one setting at a time, so the order in which a server applies them does not matter.
3. It draws 300 first tokens and compares them with a chi-square test, among the listed tokens only.
4. It places the limit for `top_k`, `min_p` and `top_p` in a clear gap between two tokens, so that rounding
   cannot move a token across it.
5. It reports a setting only if a second, fresh set of draws is wrong too.

[docs/method.md](docs/method.md) has the reasons, the measured error rates and how small a fault can be.

## What it does not do

- **It tests the first token only**, in chat format, without streaming, with logprobs switched on. A fault that
  shows up later in the text, or only without logprobs, is missed.
- **It does not find small errors.** With 300 draws, temperature 0.6 instead of 0.5 was found in 58% of
  simulated runs, 0.55 in fewer than 1%.
- **It cannot tell why.** A repetition penalty or another default you did not switch off also bends the odds.
- **It trusts the logprobs.** If the model itself computes wrong numbers, sampling can still agree with them.
- **It needs a prompt with several likely first words.** Models that always start by thinking give exit code 2.
- **It does not check** leaks between requests, caching, determinism, seeds, speed or API format. See below.

Tried with real servers: llama-server (build 12359), Ollama 0.40.8, and mlx-lm 0.31.3 and 0.32.2, on one Apple
silicon Mac, with two small models. **Not tried:** vLLM, SGLang, LM Studio, NVIDIA or AMD hardware, large models,
speculative decoding.

## Comparison with neighbours

Checked on 24 December 2026: the source of the first three, the README of the others.

| Tool | What it does | Difference |
|---|---|---|
| [llmprobe](https://github.com/ddalcu/llmprobe) | Scores a running server on API conformance, model ability, speed, isolation of parallel requests and cached answers | Much broader, and the better first choice. For sampling it checks that `top_k=1` and a tiny `top_p` act greedy, and leaves `min_p` untested. It would report the ignored `top_k` above too, but a frozen sampler passes both. It does not compare draws with logprobs. |
| [kvfuzz](https://github.com/xapqrt/kvfuzz) | Starts an engine twice and hunts for cache corruption and leaks between requests | Use it for those faults. It works at temperature 0. |
| [conform](https://github.com/natedemoss/conform) | Compares engines with a reference implementation | Needs the reference. Its logprobs checks are not written yet. |
| [inference-qa-lab](https://github.com/su0xpj-bastion/inference-qa-lab) | Among other things, chi-square tests of a sampler | Tests its own sampler, not a server. |
| [token-difr](https://github.com/adamkarvonen/token-difr) | Checks that a provider runs the model it claims | Needs trusted reference output. |

## Tests

```sh
pip install -e '.[dev]'
pytest
```

The tests start a server with known odds. Each of 11 planted faults must be reported and blamed on the right
setting, and 14 correct but awkward servers must not be accused. CI runs them on Linux and macOS.

## Licence

[MIT](LICENSE)
