#!/usr/bin/python

"""Civitai-compatible model hashes, cached, plus a CLI that writes Civitai-ready copies.

Civitai links an image to a checkpoint/LoRA page only by hash, in the A1111
'parameters' text:
    Model hash: <AutoV2>                     sha256 of the whole file, first 10 hex
    Lora hashes: "name: <AutoV3>, ..."       sha256 of the file after the safetensors
                                             header, first 12 hex (A1111's "addnet" hash)

No ComfyUI imports here, so the CLI runs with plain Python:
    python hashes.py --models /path/to/ComfyUI/models image.png [more.png ...]
For each image it writes <image dir>/CivitAI-metas/stripped-<name>: same pixels, no
workflow / prompt / other metadata, only a 'parameters' line with Steps, Model,
Model hash and Lora hashes. The original PNG is left untouched.

Depth models get no hash (see HASH_SKIP): the depth ControlNet-LoRA and depth
estimators such as Depth Anything. They shaped the image but aren't what it was made
with, so the post links only to the checkpoint and style LoRAs. --skip REGEX adds more.
"""
import hashlib
import json
import os
import struct
import threading

CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".hash_cache.json")
_lock = threading.Lock()
_cache = None


def _sha256(path, skip_safetensors_header=False):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        if skip_safetensors_header:
            n = struct.unpack("<Q", fh.read(8))[0]
            fh.seek(8 + n)
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load():
    global _cache
    if _cache is None:
        try:
            with open(CACHE_PATH, encoding="utf-8") as fh:
                _cache = json.load(fh)
        except (OSError, ValueError):
            _cache = {}
    return _cache


def _cached(path, kind):
    """kind 'v2' (whole file) or 'v3' (after safetensors header); full hex digest."""
    path = os.path.abspath(path)
    st = os.stat(path)
    with _lock:
        cache = _load()
        entry = cache.get(path)
        # Cache key policy: size + mtime. Cheap, and catches a re-downloaded or
        # replaced file. A same-size in-place edit that keeps mtime would slip by,
        # which never happens to downloaded model files in practice.
        if not entry or entry.get("size") != st.st_size or entry.get("mtime") != st.st_mtime:
            entry = {"size": st.st_size, "mtime": st.st_mtime}
            cache[path] = entry
        if kind not in entry:
            entry[kind] = _sha256(path, skip_safetensors_header=(kind == "v3"))
            tmp = CACHE_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(cache, fh, indent=1)
            os.replace(tmp, CACHE_PATH)
        return entry[kind]


def model_hash(path):
    """AutoV2, what A1111 writes as 'Model hash'."""
    return _cached(path, "v2")[:10]


def lora_hash(path):
    """AutoV3 for .safetensors (A1111 'Lora hashes'), AutoV2-length-12 otherwise."""
    if path.lower().endswith(".safetensors"):
        return _cached(path, "v3")[:12]
    return _cached(path, "v2")[:12]


def hash_fields(model_path, lora_paths):
    """{'Model hash': ..., 'Lora hashes': ...} for whatever paths resolve.
    lora_paths: list of (stem, path-or-None). Missing/unreadable files are skipped."""
    out = {}
    if model_path:
        try:
            out["Model hash"] = model_hash(model_path)
        except OSError:
            pass
    parts = []
    for stem, path in lora_paths:
        if not path:
            continue
        try:
            parts.append(f"{stem}: {lora_hash(path)}")
        except (OSError, struct.error):
            pass
    if parts:
        out["Lora hashes"] = '"' + ", ".join(parts) + '"'
    return out


# --- CLI: write stripped, hash-only copies for Civitai ---------------------
def _index_models(root):
    """stem -> path, for every model file under root."""
    found = {}
    for dirpath, _, files in os.walk(root, followlinks=True):
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() in (".safetensors", ".ckpt", ".pt", ".pth", ".bin"):
                found.setdefault(stem, os.path.join(dirpath, f))
    return found


def _chunks(data):
    i = 8
    while i < len(data):
        n = struct.unpack(">I", data[i:i + 4])[0]
        yield i, data[i + 4:i + 8], data[i + 8:i + 8 + n], 12 + n
        i += 12 + n


def _text_chunk(key, value):
    """tEXt when the value is Latin-1, iTXt (UTF-8) otherwise, like the saver."""
    import zlib
    try:
        ctype, body = b"tEXt", key.encode("latin-1") + b"\0" + value.encode("latin-1")
    except UnicodeEncodeError:
        ctype, body = b"iTXt", key.encode("latin-1") + b"\0\0\0\0\0" + value.encode("utf-8")
    return struct.pack(">I", len(body)) + ctype + body + struct.pack(">I", zlib.crc32(ctype + body))


def _read_text(ctype, body):
    """(key, value) from a tEXt / iTXt / zTXt chunk, or None."""
    import zlib
    if b"\0" not in body:
        return None
    key, rest = body.split(b"\0", 1)
    key = key.decode("latin-1")
    if ctype == b"tEXt":
        return key, rest.decode("latin-1")
    if ctype == b"zTXt":
        return key, zlib.decompress(rest[1:]).decode("latin-1")
    if ctype == b"iTXt":
        compressed = rest[0] == 1
        rest = rest[2:]                       # flag, method
        _lang, rest = rest.split(b"\0", 1)
        _tkey, text = rest.split(b"\0", 1)
        return key, (zlib.decompress(text) if compressed else text).decode("utf-8")
    return None


def params_from_fields(fields):
    """Rebuild an A1111 block from the saver's separate fields (Prompt, Model, Lora...)."""
    loras = [l.strip() for l in fields.get("Lora", "").split(",") if l.strip()]
    tags = " ".join(f"<lora:{l.split(':')[0]}:{l.split(':')[1].split('/')[0]}>" if ":" in l
                    else f"<lora:{l}:1>" for l in loras)
    pairs = [("Steps", "Steps"), ("Sampler", "Sampler"), ("Schedule type", "Scheduler"),
             ("CFG scale", "CFG"), ("Seed", "Seed"), ("Size", "Size"), ("Model", "Model"),
             ("Denoising strength", "Denoise"), ("Distilled CFG Scale", "Guidance"), ("VAE", "VAE")]
    settings = ", ".join(f"{a}: {fields[b]}" for a, b in pairs if fields.get(b))
    if not settings:
        return None
    prompt = fields.get("Prompt") or fields.get("Positive") or ""
    lines = [" ".join(t for t in (prompt, tags) if t)]
    if fields.get("Negative"):
        lines.append("Negative prompt: " + fields["Negative"])
    lines.append(settings)
    return "\n".join(l for l in lines if l)


# Models that steer an image but aren't what it's "made with" on Civitai: depth
# ControlNet-LoRAs and depth estimators. They get no hash, so a post links only to
# the checkpoint and style LoRAs. Matched against the model/LoRA name, any case.
# Add more with --skip.
HASH_SKIP = [
    r"depth[-_ ]?control",              # krea2-depth-control-lora, depth-control-lora, ...
    r"depth[-_ ]?anything",             # Depth Anything v1/v2/v3
    r"control[-_ ]?lora.*depth|depth.*control[-_ ]?lora",
    r"controlnet.*depth|depth.*controlnet",
    r"(^|[-_ ])(midas|zoe|zoedepth|leres|metric3d|marigold|lotus)([-_ .]|$)",
]


def skipped(name, extra=()):
    """True for a depth model that should get no hash (HASH_SKIP plus extra patterns)."""
    import re
    return bool(name) and any(re.search(p, name, re.I) for p in list(HASH_SKIP) + list(extra))


def civitai_params(params, fields, index, skip=()):
    """Minimal A1111 settings line Civitai needs to link a post to model pages:
    Steps (parser anchor), Model, Model hash, Lora hashes. No prompt, no negative.
    Hashes already in params are reused; the rest are computed from --models.
    Depth models (HASH_SKIP, plus `skip` patterns) get no hash.
    Returns None when no hash could be found."""
    import re
    settings = params.split("\n")[-1]
    lora_m = re.search(r'Lora hashes: "([^"]*)"', settings)
    kv = dict(p.split(": ", 1) for p in re.sub(r'Lora hashes: "[^"]*"', "", settings).split(", ")
              if ": " in p)
    model = kv.get("Model") or fields.get("Model")
    if skipped(model, skip):
        print(f"  {model}: depth model, no hash")
        model = None
    mhash = kv.get("Model hash") if model else None
    if not mhash and model and model in index:
        mhash = model_hash(index[model])
    loras = [l.split(":")[0].strip() for l in fields.get("Lora", "").split(",") if l.strip()]
    dropped = [s for s in loras if skipped(s, skip)]
    loras = [s for s in loras if s not in dropped]
    if lora_m:
        kept = [p.strip() for p in lora_m.group(1).split(",")
                if p.strip() and not skipped(p.split(":")[0].strip(), skip)]
        dropped += [p.split(":")[0].strip() for p in lora_m.group(1).split(",")
                    if p.strip() and skipped(p.split(":")[0].strip(), skip) and p.split(":")[0].strip() not in dropped]
        lhash = '"' + ", ".join(kept) + '"' if kept else None
    else:
        lhash = hash_fields(None, [(s, index.get(s)) for s in loras]).get("Lora hashes")
    if dropped:
        print("  depth LoRA, no hash:", ", ".join(dropped))
    missing = [s for s in ([model] if model and not mhash else [])
               + ([] if lora_m else loras) if s not in index]
    if missing:
        print("  not found under --models:", ", ".join(missing))
    if not mhash and not lhash:
        return None
    steps = kv.get("Steps") or fields.get("Steps")
    out = [("Steps", steps), ("Model", model), ("Model hash", mhash), ("Lora hashes", lhash)]
    return ", ".join(f"{k}: {v}" for k, v in out if v)


_DROP = (b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"tIME")


def strip_png(data, params):
    """PNG bytes with every text/EXIF/time chunk removed and one 'parameters' chunk
    added before IEND. Image chunks (IHDR, IDAT, PLTE, gAMA, iCCP, ...) are kept."""
    out = [data[:8]]
    for at, ctype, body, size in _chunks(data):
        if ctype == b"IEND":
            out.append(_text_chunk("parameters", params))
        if ctype not in _DROP:
            out.append(data[at:at + size])
    return b"".join(out)


def _pick_save_node(pb, graph, saves, filename):
    """The save node that wrote `filename`. One graph is stored in every image of a
    run, so with several save nodes (a depth map and the final image, say) the right
    one is found by its filename prefix; failing that, the first one with a sampler
    upstream. None when the image came from a save node with no sampler upstream
    (a depth map, a preprocessor preview): there's no model to link then."""
    import re
    def has_sampler(k):
        dist = pb.upstream_distances(graph, k)
        return pb.pick_anchor(graph, dist, k, lambda n: False, "farthest") != k
    def prefix_stem(k):
        inputs = graph[k].get("inputs") or {}
        pref = inputs.get("filename_prefix", inputs.get("template"))
        if not isinstance(pref, str):
            return ""
        if pref.strip() in ("", "ComfyUI") and "filename_prefix" in inputs:
            pref = pb.DEFAULT_TEMPLATE        # Save Image with the default prefix
        return pref.replace("\\", "/").rsplit("/", 1)[-1]
    def stem_regex(stem):
        # {tokens} match anything; %date:..% too. Literal text must match as written.
        parts = re.split(r"\{[^}]*\}|%[^%]*%", stem)
        return ".*?".join(re.escape(x) for x in parts) + r"_\d{5}_", sum(map(len, parts))
    if filename:
        base = os.path.basename(filename)
        matched = []
        for k in saves:
            st = prefix_stem(k)
            if st:
                rx, literal = stem_regex(st)
                if re.fullmatch(rx + r".*", base):
                    matched.append((literal, k))
        if matched:
            # the most specific prefix wins: "000depth-{time}-..." over "{time}-..."
            k = max(matched, key=lambda m: m[0])[1]
            return k if has_sampler(k) else None
    return next((k for k in saves if has_sampler(k)), None)


def params_from_graph(graph_json, prompt_override=None, filename=None):
    """Saver-style fields from ComfyUI's API graph (the 'prompt' chunk stock SaveImage
    writes), using the same graph reader as the saver. Base sampler pass is used."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pathbuilder as pb
    graph = json.loads(graph_json)
    saves = sorted((k for k, n in graph.items() if "save" in str(n.get("class_type", "")).lower()),
                   key=pb.natural_id)
    save = _pick_save_node(pb, graph, saves, filename) if saves else None
    if save is None:
        return None
    _, info = pb.build_prefix(graph, save, "{model}", sampler_pick="farthest")
    pos, neg = pb.prompt_texts(graph, info.get("anchor"))
    if prompt_override is not None:
        pos = prompt_override
    return pos, neg, info


def fix_png(path, index, prompt_override=None, skip=()):
    """Write <dir>/CivitAI-metas/stripped-<name> holding only the Civitai linking data.
    The original file is never modified."""
    data = open(path, "rb").read()
    fields = {}
    for at, ctype, body, size in _chunks(data):
        kv = _read_text(ctype, body) if ctype in (b"tEXt", b"iTXt", b"zTXt") else None
        if kv:
            fields[kv[0]] = kv[1]
    params = fields.get("parameters")
    if params is None:
        params = params_from_fields(fields)
        if params is None and "prompt" in fields:
            got = params_from_graph(fields["prompt"], prompt_override, path)
            if got:
                import sys
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                import pathbuilder as pb
                pos, neg, info = got
                w, h = struct.unpack(">II", data[16:24])
                built = pb.build_metadata(info, w, h, pos, neg)
                fields.update(built)
                params = built.get("parameters")
        if params is None and "prompt" in fields:
            print(f"{path}: made without a sampler (a depth map or other preprocessor output); "
                  "no model to link, no copy written")
            return
        if params is None:
            print(f"{path}: no 'parameters' and no saver fields; text chunks found: "
                  f"{', '.join(fields) or 'none'} (saved by a node other than Tagged Image Saver?)")
            return
    new = civitai_params(params, fields, index, skip)
    if new is None:
        print(f"{path}: no model or LoRA hash found; nothing to link, no copy written")
        return
    out_dir = os.path.join(os.path.dirname(os.path.abspath(path)), "CivitAI-metas")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "stripped-" + os.path.basename(path))
    tmp = out + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(strip_png(data, new))
    os.replace(tmp, out)
    print(f"{path} -> {out}\n  {new}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Write stripped copies of PNGs to <dir>/CivitAI-metas/ with only the hashes Civitai needs to link posts to model pages.")
    ap.add_argument("--models", required=True, action="append",
                    help="ComfyUI models dir (repeatable); searched recursively")
    ap.add_argument("--prompt", help="positive prompt hint for PNGs that only carry ComfyUI's graph "
                                     "(helps tracing; not written to the copy)")
    ap.add_argument("--skip", action="append", default=[], metavar="REGEX",
                    help="also give no hash to models/LoRAs whose name matches (repeatable); "
                         "depth ControlNet-LoRAs and depth estimators are always skipped")
    ap.add_argument("pngs", nargs="+")
    a = ap.parse_args()
    idx = {}
    for root in a.models:
        idx.update({k: v for k, v in _index_models(root).items() if k not in idx})
    for p in a.pngs:
        fix_png(p, idx, a.prompt, a.skip)
