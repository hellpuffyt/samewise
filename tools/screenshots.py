"""Run samewise against a running server and draw its real output as PNG files.

pip install pillow==12.0.0
python tools/screenshots.py ollama http://127.0.0.1:11434          # macOS: uses the system font Menlo
python tools/screenshots.py ollama http://127.0.0.1:11434 --social  # and the social preview

Every line in a picture is what the program printed in that run. docs/images/README.md says which servers ran.
"""

import os
import pty
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

IMAGES = Path(__file__).resolve().parent.parent / "docs" / "images"
FONT = "/System/Library/Fonts/Menlo.ttc"
THEMES = {
    "dark": {"back": "#0d1117", "": "#e6edf3", "31;1": "#ff7b72", "33;1": "#e3b341", "32": "#7ee787", "2": "#b1bac4"},
    "light": {"back": "#ffffff", "": "#1f2328", "31;1": "#cf222e", "33;1": "#7d4e00", "32": "#116329", "2": "#59636e"},
}
PAINTED = re.compile(r"\033\[([\d;]+)m(.*?)\033\[0m")


def capture(command):
    """Run a command in a pseudo-terminal, so that it prints in color, and return its lines."""
    os.environ.pop("NO_COLOR", None)
    chunks = []

    def read(fd):
        chunks.append(os.read(fd, 65536))
        return chunks[-1]

    pty.spawn(command, read)
    output = b"".join(chunks).decode().replace("^D\b\b", "")
    output = re.sub(r"\r+\n", "\n", output).rstrip("\n")
    return ["$ " + " ".join(command), *output.split("\n")]


def pieces(line):
    """Split a line into (color code, text)."""
    end = 0
    for match in PAINTED.finditer(line):
        yield "", line[end : match.start()]
        yield match[1], match[2]
        end = match.end()
    yield "", line[end:]


def draw(lines, theme, size=None, heading=(), scale=2):
    """Draw at double size. With `size`, center the text on a canvas of exactly that size."""
    colors = THEMES[theme]
    font = ImageFont.truetype(FONT, 14 * scale)
    big = ImageFont.truetype(FONT, 34 * scale, index=1)
    advance, step, margin = font.getlength("M"), 21 * scale, 20 * scale
    longest = max(len(PAINTED.sub(r"\2", line)) for line in lines)
    width, height = int(longest * advance) + 2 * margin, len(lines) * step + 2 * margin
    left, top = margin, margin
    if size:
        head = 60 * scale + step + margin
        left, top = (size[0] - longest * advance) / 2, (size[1] - len(lines) * step - head) / 2
        assert left > 0 and top > 0, (left, top)
        width, height = size
    image = Image.new("RGB", (width, height), colors["back"])
    canvas = ImageDraw.Draw(image)
    if size:
        canvas.text((left, top), heading[0], font=big, fill=colors[""])
        canvas.text((left, top + 52 * scale), heading[1], font=font, fill=colors["2"])
        top += head
    for number, line in enumerate(lines):
        x = left
        for code, text in pieces(line):
            canvas.text((x, top + number * step), text, font=font, fill=colors[code])
            x += len(text) * advance
    return image


def main():
    label, *command = sys.argv[1:]
    social = "--social" in command
    lines = capture(["samewise", *(word for word in command if word != "--social")])
    for theme in THEMES:
        draw(lines, theme).save(IMAGES / f"{label}-{theme}.png", optimize=True)
    if social:
        heading = ("samewise", "Does your local LLM server sample the way you asked?")
        # The command, the first fault with its table, and the last line. The whole run is in the other pictures.
        first = next(i for i, line in enumerate(lines) if "WRONG" in line)
        after = next(i for i in range(first + 1, len(lines)) if "looks ignored" in lines[i])
        image = draw([lines[0], "", *lines[first : after + 1], "", lines[-1]], "dark", (2560, 1280), heading, 3)
        image.resize((1280, 640), Image.Resampling.LANCZOS).save(IMAGES / "social-preview.png", optimize=True)


if __name__ == "__main__":
    main()
