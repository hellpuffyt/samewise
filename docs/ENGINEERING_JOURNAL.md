# Engineering journal

Decisions, wrong turns and evidence for version 0.1.0, 24 December 2026.

## 1. Is there room for this tool?

The first plan had four checks for a running server: no leaks between parallel requests, cached answers equal to
uncached ones, sampling that follows the logprobs, and logprobs that do not depend on how many are asked for.

Searched on the day the work started: GitHub repositories and issues, PyPI (all 976,676 names against a pattern),
npm, crates.io and the web. The source of the nearest tools was read.

- [llmprobe](https://github.com/ddalcu/llmprobe) 0.6.21 already does the first two on a running server: "concurrent
  requests stay isolated" and "a cache hit does not change the answer". It also checks that greedy output has the
  highest logprob and that streamed logprobs equal the others.
- [kvfuzz](https://github.com/xapqrt/kvfuzz) does both in more depth, on engines that it starts itself.
- For sampling, llmprobe checks that `top_k=1` repeats itself and that a tiny `top_p` does. Its source says that
  a behavioural check for `min_p` is not worth the requests. So it would also report the `top_k` that Ollama ignores,
  but a frozen sampler repeats itself and passes both.
- [conform](https://github.com/natedemoss/conform) plans logprobs checks and has none yet.
- No tool was found that compares what a server draws with the server's own logprobs.

Result: the two checks that are taken were dropped. What is left is one question, whether the server samples the
way you asked.

## 2. Is it a real problem?

- mlx-lm [#1675](https://github.com/ml-explore/mlx-lm/issues/1675), a duplicate of
  [#1245](https://github.com/ml-explore/mlx-lm/issues/1245): every server request above temperature 0 got a frozen
  sampler. `--temp`, `--top-p`, `--top-k` and `--min-p` had no effect.
- Ollama [#17744](https://github.com/ollama/ollama/issues/17744) and
  [#18690](https://github.com/ollama/ollama/issues/18690): the OpenAI endpoint silently replaced the model's own
  `temperature` and `top_p`.
- Ollama [#11249](https://github.com/ollama/ollama/pull/11249), open: asks to pass native settings through that
  endpoint.

These issues have few reactions, so demand is thin. One report was dropped as evidence:
vLLM [#44319](https://github.com/vllm-project/vllm/issues/44319) is titled as logprobs that change with the number
requested, but a comment there traces it to two tokens that print as the same text.

## 3. First proof, before any tool code

A throwaway script asked llama-server (build 12359) and Ollama 0.40.8 for 300 first tokens per setting, with the
same Qwen2.5 0.5B file.

- Logprobs did not change with temperature, `top_k` or `top_p`. So they are from before sampling, and comparing
  draws with them directly would accuse a correct server.
- Listed logprobs moved a little between requests. Measured by token later: up to 0.062 between identical requests.
- llama-server drew 2 different tokens with `top_k=2`, Ollama drew 26.

## 4. Wrong turns

Each of these was an accusation of a correct server, or of the wrong part. Each has a test now.

1. **Two tokens with one text.** "A logprob changes: -4.43 with 5, -5.95 with 20." Both numbers were right, for two
   tokens that print the same. The likelier one is compared now.
2. **`top_p` on Ollama.** Drew "Hello" 100% instead of 81%. Ollama keeps its default `top_k` of 40, which scales the
   rest up before `top_p`, so the limit fell inside the first token. The limit is now placed where both agree.
3. **mlx-lm 0.32.2 looked frozen**: 300 times "One". The answers did vary. With `top_logprobs`, its logprobs name
   the likeliest token instead of the drawn one. That became a check of its own, and draws are now taken from the
   answer when the two differ.
4. **Temperature 2** seemed better than 1.5 on the test server, but on a full vocabulary most draws were unlisted
   tokens and the result was `unclear`. Back to 1.5.
5. **More draws.** 3000 draws found smaller faults and also accused correct servers, because rounding differences
   became significant. The limit is 1000.
6. **mlx-lm 0.31.3 closes the connection** instead of answering "bad request" to `top_logprobs=20`. That now counts
   as a refusal, and a smaller number is tried.

## 5. Decisions

| Question | Decision |
|---|---|
| Chi-square or an exact test | Chi-square. Its error at small p is measured in `docs/method.md`, and a second set of draws is needed anyway |
| `top_p` together with a temperature | Not tested. Engines differ in the order, and neither order is wrong |
| Many tokens per request | Rejected. One token is simple to explain and enough for every fault seen so far |
| A setting that the server refuses | `refused`, not `WRONG`. A refusal is honest |
| Seeds, determinism, streaming, leaks, caching | Left out. llmprobe covers most of it |
| Redirects | Not followed, because Python would send the API key along |

## 6. Results

Real servers, one Apple silicon Mac:

| Server | Model | Result |
|---|---|---|
| llama-server build 12359 | Qwen2.5 0.5B | 20 runs, 160 checks, all `ok` |
| Ollama 0.40.8 | Qwen2.5 0.5B | `top_k` and `min_p` ignored, 6 `ok`, in the 3 runs made for pictures |
| mlx-lm 0.31.3, mlx 0.32.0 | SmolLM 135M | The same token in all 300 draws, for all 5 settings tested |
| mlx-lm 0.32.2, mlx 0.33.0 | SmolLM 135M | Sampler `ok`; logprobs name the wrong token |

The run with mlx-lm 0.32.2 was made before temperature 2 was changed back to 1.5. Ollama's source for 0.40.25, the
newest release that day, still has no `top_k` or `min_p` in its OpenAI request; that version was not run.

Tests:

```text
macOS 27, Python 3.10    42 passed in 48.90s
macOS 27, Python 3.14    42 passed in 43.05s
Debian container on Linux 6.8 (arm64), Python 3.12    42 passed in 42.35s
```

To see whether the tests notice, seven protections were removed one at a time in a copy: the `top_p` placement, the
choice between two tokens with one text, the hang-up rule, the `Ġ` rule, the name check, the temperature formula and
the rule for answers without a token. The tests failed each time.

## 7. Not proven

- vLLM, SGLang, LM Studio, NVIDIA and AMD hardware, large models and speculative decoding were not tried.
- Error rates come from simulated draws with one set of odds.
- No one but the author has used it.
