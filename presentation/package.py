"""Export the seminar talk with all figures and recorded runs in one HTML file."""

import argparse
from base64 import b64encode
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
# Permanent links to the revision that contains the underlying experiments.
SOURCE = "https://github.com/ebulochkin/gsais-reproduction/blob/5e5666ddfc05cf0e105cc7c699eae3f0339a085e/"


def image(name):
    mime = {".svg": "image/svg+xml", ".png": "image/png"}[Path(name).suffix]
    return "data:" + mime + ";base64," + b64encode((HERE / name).read_bytes()).decode("ascii")


def script_value(value):
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")


def embed(directory, name, scripts):
    page = (directory / "index.html").read_text(encoding="utf-8")
    css = (directory / f"{name}.css").read_text(encoding="utf-8")
    page, count = re.subn(r'<link [^>]*rel="stylesheet"[^>]*>', lambda _: f"<style>{css}</style>", page)
    if count != 1:
        raise ValueError(f"Expected a stylesheet in {directory}")
    page, count = re.subn(r'<script [^>]*src="[^"]+"[^>]*></script>', "", page)
    if count != len(scripts):
        raise ValueError(f"Unexpected script list in {directory}")
    for source in scripts:
        js = (directory / source).read_text(encoding="utf-8")
        if "</script" in js.lower():
            raise ValueError(f"Unsafe inline script {source}")
        page = page.replace("</body>", f"<script>{js}</script>\n</body>")
    return page


def build():
    demo = embed(HERE / "demo", "demo", ["replays.js", "demo.js"])
    html = embed(HERE, "style", ["deck.js"])
    html = re.sub(r'(<img\b[^>]*?\bsrc=")([^"]+)(")', lambda m: m[1]+image(m[2])+m[3], html)
    for path in set(re.findall(r'download="[^"]+" href="(\.\./results/[^"]+)"', html)):
        media = {".csv": "text/csv", ".zip": "application/zip"}[Path(path).suffix]
        encoded = b64encode((HERE / path).read_bytes()).decode("ascii")
        html = html.replace(f'href="{path}"', f'href="data:{media};base64,{encoded}"')
    html = html.replace('href="../', f'href="{SOURCE}')
    html = re.sub(r'href="demo/index.html\?([^"]+)"', r'href="#robot-paths" data-replay="\1"', html)
    stages = [image(f"assets/landscape-stage-{i}.svg") for i in range(3)]
    data = (f"<script>window.landscapeImages={script_value(stages)};\n"
            f"window.embeddedDemo={script_value(demo)};</script>\n")
    for name in sorted(set(re.findall(r'data-film="([a-z-]+)"', html))):
        video = b64encode((HERE / "assets" / f"{name}.mp4").read_bytes()).decode("ascii")
        data += f'<script type="application/octet-stream" id="mp4-{name}">{video}</script>\n'
    return html.replace("</body>", data + "</body>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    if output.resolve() in (HERE / "index.html", HERE / "demo/index.html"):
        parser.error("Choose an output path distinct from the source files.")
    output.write_text(build(), encoding="utf-8")
    print(f"{output} ({output.stat().st_size / 1e6:.2f} MB)")
