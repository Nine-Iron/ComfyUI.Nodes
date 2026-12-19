"""Black panel to the right of an image listing the models that made it.

Used by the Tagged Image Saver (model_panel option) and runnable on PNGs already saved:

    python panel.py [--width N] [--font-size N] image.png [more.png ...]

Each copy goes to <dir>/model-panel/<name> with the original's text metadata kept.
The original file is never modified.
"""
from __future__ import annotations

import json
import os
import re

from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

try:
    from .pathbuilder import find_text_encoders, find_vae, fmt_num, model_stem
except ImportError:  # run as a script
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pathbuilder import find_text_encoders, find_vae, fmt_num, model_stem

FONT_PATHS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "DejaVuSans.ttf",
)
HEADER_COLOR = (255, 255, 255)
ENTRY_COLOR = (200, 200, 200)
OUT_SUBDIR = "model-panel"


# --- lines ---------------------------------------------------------------
def panel_lines(checkpoint=None, loras=None, vae=None, encoders=None) -> list[tuple[str, str]]:
    """[(kind, text)] with kind 'header' or 'entry'.
    loras: [{'name', 'model', 'clip'}] as pathbuilder.collect_loras gives them.
    encoders: text encoder file names (or stems)."""
    lines = []
    if checkpoint:
        lines += [("header", "Checkpoint"), ("entry", model_stem(checkpoint))]
    lines.append(("header", "LoRAs"))
    if loras:
        for lora in loras:
            text = f"{model_stem(lora['name'])}  {fmt_num(lora.get('model'))}"
            clip = lora.get("clip")
            if clip is not None and clip != lora.get("model"):
                text += f" / clip {fmt_num(clip)}"
            lines.append(("entry", text))
    else:
        lines.append(("entry", "none"))
    if vae:
        lines += [("header", "VAE"), ("entry", model_stem(vae))]
    if encoders:
        lines.append(("header", "Text Encoder" if len(encoders) == 1 else "Text Encoders"))
        lines += [("entry", model_stem(e)) for e in encoders]
    return lines


# --- drawing -------------------------------------------------------------
def _font(size):
    for path in FONT_PATHS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _wrap(draw, text, font, max_w):
    """Split text into lines no wider than max_w (breaks words that are too long)."""
    out, line = [], ""
    for word in re.split(r"(\s+|(?<=[_\-]))", text):
        if not word:
            continue
        trial = line + word
        if draw.textlength(trial, font=font) <= max_w:
            line = trial
            continue
        if line.strip():
            out.append(line.rstrip())
        line = word.lstrip()
        while line and draw.textlength(line, font=font) > max_w:
            cut = len(line)
            while cut > 1 and draw.textlength(line[:cut], font=font) > max_w:
                cut -= 1
            out.append(line[:cut])
            line = line[cut:]
    if line.strip():
        out.append(line.rstrip())
    return out or [""]


def add_panel(img: Image.Image, lines, width=0, font_size=0) -> Image.Image:
    """img widened with a black panel on the right holding lines."""
    w, h = img.size
    panel_w = int(width) if width and width > 0 else max(320, int(w * 0.35))
    size = int(font_size) if font_size and font_size > 0 else max(14, h // 40)
    head_font, entry_font = _font(int(size * 1.1)), _font(size)

    canvas = Image.new("RGB", (w + panel_w, h), (0, 0, 0))
    canvas.paste(img.convert("RGB"), (0, 0))
    draw = ImageDraw.Draw(canvas)

    pad = max(10, size)
    indent = size
    line_h = int(size * 1.35)
    x0, bottom = w + pad, h - pad

    # Lay out first: (x, y, text, font, color), so overflow can end on a "…" line.
    rows, y = [], pad
    for i, (kind, text) in enumerate(lines):
        header = kind == "header"
        font = head_font if header else entry_font
        color = HEADER_COLOR if header else ENTRY_COLOR
        x = x0 if header else x0 + indent
        if header and i:
            y += line_h // 2
        for part in _wrap(draw, text, font, panel_w - (x - w) - pad):
            rows.append((x, y, part, font, color))
            y += line_h

    fits = [r for r in rows if r[1] + line_h <= bottom]
    if len(fits) < len(rows) and fits:
        x, y, _, _, _ = fits[-1]
        fits[-1] = (x, y, "…", entry_font, ENTRY_COLOR)
    for x, y, part, font, color in fits:
        draw.text((x, y), part, fill=color, font=font)
    return canvas


# --- reading saved PNGs --------------------------------------------------
def _loras_from_field(text):
    """'name:0.8, other:0.65/0.5' -> [{'name', 'model', 'clip'}]."""
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        name, _, strength = part.rpartition(":")
        if not name:
            name, strength = part, "1"
        model, _, clip = strength.partition("/")
        try:
            m = float(model)
            c = float(clip) if clip else None
        except ValueError:
            name, m, c = part, 1.0, None
        out.append({"name": name.strip(), "model": m, "clip": c})
    return out


def _encoders_from_field(text):
    return [e.strip() for e in str(text or "").strip('"').split(",") if e.strip()]


def _models_from_parameters(params):
    settings = params.strip().split("\n")[-1]
    kv = {m.group(1).strip(): m.group(2).strip().strip('"') for m in
          re.finditer(r'\s*([^:,"]+?):\s*("(?:[^"\\]|\\.)*"|[^,]*)\s*(?:,|$)', settings)}
    loras = []
    for name, weight in re.findall(r"<lora:([^:>]+):([^:>]+)(?::[^>]*)?>", params):
        try:
            loras.append({"name": name, "model": float(weight), "clip": None})
        except ValueError:
            loras.append({"name": name, "model": 1.0, "clip": None})
    return kv.get("Model"), loras, kv.get("VAE"), _encoders_from_field(kv.get("Text Encoder"))


def _models_from_graph(graph_json):
    try:
        import pathbuilder as pb
    except ImportError:
        from . import pathbuilder as pb
    graph = json.loads(graph_json)
    saves = [k for k, n in graph.items() if "save" in str(n.get("class_type", "")).lower()]
    if not saves:
        return None
    _, info = pb.build_prefix(graph, saves[0], "{model}", sampler_pick="farthest")
    return (info["fields"].get("model"), info.get("loras") or [], find_vae(graph, saves[0]),
            find_text_encoders(graph, saves[0]))


def models_from_text(text: dict):
    """(checkpoint, loras, vae, text encoders) from PNG text chunks, or None if nothing found."""
    try:
        from .encoder import encoders_from_text
    except ImportError:
        from encoder import encoders_from_text
    if text.get("Checkpoint") or text.get("Model") or text.get("Lora"):
        # Saved before the Text Encoder field existed: take it from the stored graph.
        return (text.get("Checkpoint") or text.get("Model"),
                _loras_from_field(text.get("Lora", "")), text.get("VAE"),
                encoders_from_text(text))
    if text.get("parameters"):
        got = _models_from_parameters(text["parameters"])
        if any(got):
            return got[:3] + (got[3] or encoders_from_text(text),)
    if text.get("prompt"):
        try:
            got = _models_from_graph(text["prompt"])
        except Exception:
            got = None
        if got and any(got):
            return got
    return None


def _copy_text(text: dict) -> PngInfo:
    png = PngInfo()
    for key, value in text.items():
        if not isinstance(value, str):
            continue
        try:
            value.encode("latin-1")
            png.add_text(key, value)
        except UnicodeEncodeError:
            png.add_itxt(key, value)
    return png


def panel_png(path, width=0, font_size=0):
    """Write <dir>/model-panel/<name> with the panel added. Original untouched."""
    with Image.open(path) as im:
        im.load()
        text = dict(getattr(im, "text", {}) or {})
        models = models_from_text(text)
        if models is None:
            print(f"{path}: no model info in its metadata "
                  f"(text chunks: {', '.join(text) or 'none'}); skipped")
            return None
        out_img = add_panel(im, panel_lines(*models), width, font_size)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(path)), OUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.basename(path))
    tmp = out + ".tmp"
    out_img.save(tmp, format="PNG", pnginfo=_copy_text(text))
    os.replace(tmp, out)
    print(f"{path} -> {out}")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Write copies of PNGs to <dir>/model-panel/ with a "
                                             "black panel on the right listing the models used.")
    ap.add_argument("--width", type=int, default=0, help="panel width in px (0 = 35%% of image)")
    ap.add_argument("--font-size", type=int, default=0, help="font size in px (0 = image height / 40)")
    ap.add_argument("pngs", nargs="+")
    a = ap.parse_args()
    for p in a.pngs:
        try:
            panel_png(p, a.width, a.font_size)
        except Exception as exc:
            print(f"{p}: failed ({exc})")
