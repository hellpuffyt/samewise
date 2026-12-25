# How the pictures were made

`tools/screenshots.py` runs `samewise` against a server that is already running and draws what it printed.
Nothing is edited. The draws, and so the numbers, change with every run. It needs macOS, because it uses the
system font Menlo.

```sh
pip install . pillow==12.0.0
```

The server for `frozen-*.png`, in a virtual environment of its own on an Apple silicon Mac:

```sh
pip install mlx-lm==0.31.3 mlx==0.32.0 "transformers<6"
python -m mlx_lm server --model mlx-community/SmolLM-135M-Instruct-4bit --port 8080
```

| Picture | Server | Command |
|---|---|---|
| `ollama-*.png` | Ollama 0.40.8 with `qwen2.5:0.5b`: `ollama serve` | `python tools/screenshots.py ollama http://127.0.0.1:11434` |
| `frozen-*.png`, `social-preview.png` | mlx-lm 0.31.3 with mlx 0.32.0, started as above. It lists the models in the Hugging Face cache; if there are more, add `--model` | `python tools/screenshots.py frozen http://127.0.0.1:8080 --social` |
| `correct-*.png` | llama.cpp build 12359 with the model file that Ollama downloaded: `llama-server -m FILE --alias qwen2.5-0.5b --port 8080` | `python tools/screenshots.py correct http://127.0.0.1:8080` |

`social-preview.png` shows a part of that run: the command, the settings that are wrong and the last line. The
two lines at the top are not output.

In `ollama-*.png` both ignored settings show the same 111 draws. That is no mistake: the second set of draws sends the
same list of seeds for every setting, and Ollama uses the seeds.

Models: Qwen2.5 0.5B Instruct and SmolLM 135M Instruct, both under the Apache 2.0 licence. No model is part of
this repository.
