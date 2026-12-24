# Contributing

A useful bug report has the output of `samewise --json`, and the name, version and start command of the server.
Remove private addresses and model names first.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
ruff check . && ruff format --check .
mypy
pytest
```

- A false accusation is the worst bug here. If a correct server is called `WRONG`, add its behaviour to
  `HARMLESS` in `tests/faulty_server.py` first (or `AMBIGUOUS`, if `unclear` is the right answer), and see the test
  fail.
- A new check needs a planted fault that it finds, and must stay silent on every server in `HARMLESS` and `AMBIGUOUS`.
- If you change a limit, run `python tools/measure.py` (a few minutes) and update `docs/method.md`.
- It uses the Python standard library only.
- When there is too little to judge, the answer is `unclear`, never a guess.
