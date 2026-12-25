# Changelog

## 0.1.0 (25 December 2026)

First version.

- Compares the first tokens a running server draws with its own logprobs, for temperature, `top_k`, `min_p` and
  `top_p`.
- Checks that the logprobs name the token in the answer, and that they do not change with `top_logprobs`.
- Says `IGNORED` if the draws fit the request without a setting, `WRONG` if they fit neither, and `unclear` if the
  evidence can be read in two ways.
- Asks for `--remote` before it sends anything to a public address.
- `--json` for scripts. Exit codes 0, 1, 2 and 3.
