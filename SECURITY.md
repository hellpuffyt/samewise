# Security

## Reporting a problem

Use GitHub's private vulnerability reporting: the **Security** tab of this repository, then **Report a
vulnerability**. Please do not open a public issue for it. Only the latest version gets fixes.

What counts: any way in which a server's answer runs code, reads files or controls your terminal, or in which
samewise sends the key to another address than the one you gave.

## What to know

- It sends requests only to the address you give, and only its own prompts or the one you pass. It does not
  follow redirects and does not use a proxy, also not one from `http_proxy`.
- `SAMEWISE_API_KEY` is sent to that address, in clear text if the address starts with `http://`.
- A public address needs `--remote`, because a run sends thousands of requests.
- Text from the server is printed as ASCII with escapes. If the server repeats the key, it is printed as
  `***`, unless the key is shorter than 8 characters. An address with a name and password in it is refused.
- An answer of more than 8 MB, or one that takes longer than `--timeout`, ends the run. A server that sends its
  headers byte by byte can still hold it longer; press Ctrl-C.
- `tests/faulty_server.py` listens on 127.0.0.1 only.
