# Changelog

## 0.1.0 (unreleased)

First version.

- Compares the first tokens a running server draws with its own logprobs, for temperature, `top_k`, `min_p` and
  `top_p`.
- Checks that the logprobs name the token in the answer, and that they do not change with `top_logprobs`.
- `--json` for scripts. Exit codes 0, 1 and 2.
