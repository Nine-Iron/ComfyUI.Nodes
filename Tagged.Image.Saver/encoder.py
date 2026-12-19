#!/usr/bin/python
"""Add the 'Text Encoder' field to PNGs saved before the saver listed it.

    python encoder.py image.png [more.png ...]
    python encoder.py ~/ComfyUI/output            (folders are searched with their subfolders)

The text encoder (CLIP / T5 / LLM file) is read from the graph stored in the image:
ComfyUI's API graph ('prompt') when it is there, else the workflow ('workflow').
Each image that names one gets a copy at <dir>/text-encoder/<name> with every
original chunk kept, a 'Text Encoder' field added and 'Text Encoder: ...' added to
the A1111 'parameters' settings line. The original file is never modified.

Skipped, with a message: images that already have the field, images with no stored
graph, and images whose checkpoint brought its own text encoder (no separate loader).
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hashes  # noqa: E402  (PNG chunk helpers)
import pathbuilder as pb  # noqa: E402

OUT_SUBDIR = "text-encoder"
# Folders the repo's tools write copies into: never read as input.
SKIP_DIRS = {OUT_SUBDIR, "CivitAI-metas", "model-panel"}
_LOADER = re.compile(r"clip|text.?encoder|t5|llm", re.I)
_VISION = re.compile(r"vision", re.I)


def _from_api_graph(graph: dict) -> list[str]:
    """Encoders upstream of the graph's save nodes; every connected loader if none is found."""
    saves = sorted((k for k, n in graph.items() if "save" in str(n.get("class_type", "")).lower()),
                   key=pb.natural_id)
    out = []
    for save in saves:
        for e in pb.find_text_encoders(graph, save):
            if e not in out:
                out.append(e)
    if out or saves:
        return out
    used = {str(v[0]) for n in graph.values() for v in (n.get("inputs") or {}).values() if pb.is_link(v)}
    for nid in sorted(graph, key=pb.natural_id):
        if nid in used:
            out += [e for e in pb.encoders_of_node(graph, nid) if e not in out]
    return out


def _from_workflow(wf: dict) -> list[str]:
    """Encoders on connected, active text-encoder loaders in a UI workflow (and its subgraphs)."""
    nodes = list(wf.get("nodes") or [])
    for sub in (wf.get("definitions") or {}).get("subgraphs") or []:
        nodes += sub.get("nodes") or []
    out = []
    for n in sorted(nodes, key=lambda n: pb.natural_id(str(n.get("id", "")))):
        kind = str(n.get("type", ""))
        if n.get("mode") in (2, 4) or _VISION.search(kind) or not _LOADER.search(kind):
            continue
        if not any(o.get("links") for o in n.get("outputs") or []):
            continue                                   # loaded but not wired to anything
        vals = n.get("widgets_values")
        if isinstance(vals, dict):
            vals = [v for k, v in sorted(vals.items()) if pb.ENCODER_INPUT.match(k)]
        for v in vals or []:
            if (isinstance(v, str) and v.lower().endswith(pb.MODEL_EXTENSIONS)
                    and not pb.name_is_off(v) and v not in out):
                out.append(v)
    return out


def encoders_from_text(text: dict) -> list[str]:
    """Text encoder files named by a PNG's text chunks (the field, then the stored graphs)."""
    if text.get("Text Encoder"):
        return [e.strip() for e in text["Text Encoder"].strip('"').split(",") if e.strip()]
    for key, reader in (("prompt", _from_api_graph), ("workflow", _from_workflow)):
        try:
            graph = json.loads(text[key]) if text.get(key) else None
        except ValueError:
            graph = None
        if isinstance(graph, dict):
            got = reader(graph)
            if got:
                return got
    return []


def add_encoder(path: str) -> str | None:
    """Write <dir>/text-encoder/<name> with the field added. Returns the new path or None."""
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        print(f"{path}: not a PNG; skipped")
        return None
    text = hashes._text_fields(data)
    if text.get("Text Encoder"):
        print(f"{path}: already lists Text Encoder ({text['Text Encoder']}); skipped")
        return None
    if not (text.get("prompt") or text.get("workflow")):
        print(f"{path}: no workflow or graph stored in it; skipped")
        return None
    encoders = encoders_from_text(text)
    if not encoders:
        print(f"{path}: no separate text encoder loader (the checkpoint's own is used); skipped")
        return None
    value = pb.format_encoders(encoders)

    params = text.get("parameters")
    new_params = None
    if params:
        lines = params.rstrip("\n").split("\n")
        if re.match(hashes.SETTINGS_LINE, lines[-1]) and "Text Encoder:" not in lines[-1]:
            lines[-1] += ", Text Encoder: " + pb.a1111_value(value)
            new_params = "\n".join(lines)

    out = [data[:8]]
    for at, ctype, body, size in hashes._chunks(data):
        kv = hashes._read_text(ctype, body) if ctype in (b"tEXt", b"iTXt", b"zTXt") else None
        if new_params is not None and kv and kv[0] == "parameters":
            out.append(hashes._text_chunk("parameters", new_params))
            continue
        if ctype == b"IEND":
            out.append(hashes._text_chunk("Text Encoder", value))
        out.append(data[at:at + size])

    out_dir = os.path.join(os.path.dirname(os.path.abspath(path)), OUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, os.path.basename(path))
    with open(dest + ".tmp", "wb") as fh:
        fh.write(b"".join(out))
    os.replace(dest + ".tmp", dest)
    print(f"{path} -> {dest}\n  Text Encoder: {value}")
    return dest


def _pngs(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                for f in sorted(files):
                    if f.lower().endswith(".png"):
                        yield os.path.join(root, f)
        else:
            yield p


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Write copies of PNGs to <dir>/text-encoder/ with the "
                                             "text encoder from their stored workflow listed as "
                                             "'Text Encoder'. Originals are never changed.")
    ap.add_argument("paths", nargs="+", help="PNG files or folders (searched with subfolders)")
    a = ap.parse_args()
    done = seen = 0
    for p in _pngs(a.paths):
        seen += 1
        try:
            done += add_encoder(p) is not None
        except Exception as exc:
            print(f"{p}: failed ({exc})")
    print(f"{done} of {seen} image(s) copied with Text Encoder added.")
