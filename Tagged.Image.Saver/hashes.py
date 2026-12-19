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

Upscaled (or otherwise reworked) images that lost the model and LoRA info get it
back from the image they were made from:
    python hashes.py --models M --from original.png upscaled.png
    python hashes.py --models M --originals DIR upscaled.png [more.png ...]
--originals finds each one's original under DIR by comparing the pictures. This writes
<upscaled dir>/CivitAI-metas/meta-<name>: the upscaled image with all its own
metadata, plus whatever generation info it lacks from the original (prompt, model,
LoRAs, sampler, steps, seed, hashes). Size, denoise and hires/upscale settings are
never taken from the original, and the original's workflow is not copied. The
stripped-<name> copy for Civitai is written from it as usual.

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
            if st.st_size > 256 << 20:
                print(f"  hashing {os.path.basename(path)} ({st.st_size / (1 << 30):.1f} GB; once, then cached) ...",
                      flush=True)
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
             ("Denoising strength", "Denoise"), ("Distilled CFG Scale", "Guidance"), ("VAE", "VAE"),
             ("Text Encoder", "Text Encoder")]
    quote = lambda v: '"' + v.replace('"', "'") + '"' if "," in v else v
    settings = ", ".join(f"{a}: {quote(fields[b])}" for a, b in pairs if fields.get(b))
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


def fix_png(path, index, prompt_override=None, skip=(), out=None):
    """Write <dir>/CivitAI-metas/stripped-<name> (or `out`) holding only the Civitai
    linking data. The original file is never modified."""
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
    if out is None:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(path)), "CivitAI-metas")
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, "stripped-" + os.path.basename(path))
    tmp = out + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(strip_png(data, new))
    os.replace(tmp, out)
    print(f"{path} -> {out}\n  {new}")


# --- --from: give a reworked image the original's generation info -----------
# Never taken from the original: they describe the resize/upscale, not the generation.
RESIZE_SETTING = r"^(Size|Denoising strength|Hires .*|Upscale.*|Upscaler.*|.*upscale.*)$"
RESIZE_FIELD = ("Size", "Denoise")
GRAPH_CHUNKS = ("prompt", "workflow")       # the upscale's own graph stays its own
SAVER_FIELDS = ("Prompt", "Negative", "Model", "Checkpoint", "Sampler", "Scheduler", "Steps",
                "CFG", "Seed", "Guidance", "Lora", "VAE", "Text Encoder")


def _text_fields(data):
    out = {}
    for _, ctype, body, _ in _chunks(data):
        if ctype in (b"tEXt", b"iTXt", b"zTXt"):
            kv = _read_text(ctype, body)
            if kv:
                out[kv[0]] = kv[1]
    return out


SETTINGS_LINE = (r"^\s*(Steps|Size|Sampler|Schedule type|CFG scale|Seed|Model|Model hash|VAE|Text Encoder|"
                 r"Denoising strength|Lora hashes|Distilled CFG Scale|Hires [^:,]+): ")


def split_params(params):
    """A1111 text -> (prompt, negative, [(key, value), ...]) with quoted values kept whole."""
    import re
    lines = params.strip("\n").split("\n")
    settings = []
    if lines and re.match(SETTINGS_LINE, lines[-1]):
        last = lines.pop()
        settings = [(m.group(1).strip(), m.group(2).strip()) for m in
                    re.finditer(r'\s*([^:,"]+?):\s*("(?:[^"\\]|\\.)*"|[^,]*)\s*(?:,|$)', last) if m.group(1).strip()]
    text = "\n".join(lines)
    prompt, _, negative = text.partition("Negative prompt: ")
    return prompt.strip(), negative.strip(), settings


def join_params(prompt, negative, settings):
    lines = [prompt] if prompt else []
    if negative:
        lines.append("Negative prompt: " + negative)
    if settings:
        lines.append(", ".join(f"{k}: {v}" for k, v in settings if v))
    return "\n".join(lines)


def _params_of(path, data, fields):
    """The image's A1111 text, rebuilt from the saver fields or the ComfyUI graph if need be."""
    params = fields.get("parameters") or params_from_fields(fields)
    if params is None and "prompt" in fields:
        try:
            got = params_from_graph(fields["prompt"], None, path)
        except Exception:
            got = None
        if got:
            import sys
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import pathbuilder as pb
            pos, neg, info = got
            w, h = struct.unpack(">II", data[16:24])
            built = pb.build_metadata(info, w, h, pos, neg)
            for k, v in built.items():
                fields.setdefault(k, v)
            params = built.get("parameters")
    return params


def _lora_entries(value):
    v = value.strip().strip('"')
    return [p.strip() for p in v.split(",") if p.strip()]


def merge_meta(orig_path, up_path, index):
    """(up_data, {text key: value}) where the upscaled image's text is kept and
    everything missing is filled in from the original. Returns None with a message
    when the original has nothing to give."""
    import re
    od, ud = open(orig_path, "rb").read(), open(up_path, "rb").read()
    of, uf = _text_fields(od), _text_fields(ud)
    op = _params_of(orig_path, od, of)
    if not op and not any(of.get(k) for k in ("Model", "Lora")):
        print(f"{orig_path}: no generation info to copy (no 'parameters', saver fields or sampler graph)")
        return None
    up = _params_of(up_path, ud, dict(uf))
    o_prompt, o_neg, o_set = split_params(op or "")
    u_prompt, u_neg, u_set = split_params(up or "")
    w, h = struct.unpack(">II", ud[16:24])

    settings = list(u_set)
    have = {k for k, _ in settings}
    added = []
    for k, v in o_set:
        if k in have or re.match(RESIZE_SETTING, k, re.I):
            continue
        if k == "Lora hashes":
            continue                        # merged below
        settings.append((k, v)); have.add(k); added.append(k)
    # LoRA hashes: the upscaled image's own, plus the original's not already there.
    o_lh = dict((e.split(":")[0].strip(), e) for e in _lora_entries(dict(o_set).get("Lora hashes", "")))
    u_lh = dict((e.split(":")[0].strip(), e) for e in _lora_entries(dict(settings).get("Lora hashes", "")))
    new_lh = [e for n, e in o_lh.items() if n not in u_lh]
    if new_lh:
        merged = '"' + ", ".join(list(u_lh.values()) + new_lh) + '"'
        settings = [(k, v) for k, v in settings if k != "Lora hashes"] + [("Lora hashes", merged)]
        added.append("Lora hashes")
    if "Size" not in have:
        settings.insert(min(len(settings), 5), ("Size", f"{w}x{h}"))

    # Hashes the original never had: compute them from --models.
    keys = dict(settings)
    model = keys.get("Model")
    if model and "Model hash" not in keys and model in index and not skipped(model):
        settings.insert([k for k, _ in settings].index("Model") + 1, ("Model hash", model_hash(index[model])))
        added.append("Model hash")
    lora_field = uf.get("Lora") or of.get("Lora") or ""
    names = [l.split(":")[0].strip() for l in lora_field.split(",") if l.strip()]
    hashed = {e.split(":")[0].strip() for e in _lora_entries(dict(settings).get("Lora hashes", ""))}
    extra = hash_fields(None, [(n, index.get(n)) for n in names if n not in hashed and not skipped(n)])
    if extra.get("Lora hashes"):
        cur = _lora_entries(dict(settings).get("Lora hashes", ""))
        merged = '"' + ", ".join(cur + _lora_entries(extra["Lora hashes"])) + '"'
        settings = [(k, v) for k, v in settings if k != "Lora hashes"] + [("Lora hashes", merged)]
        added.append("Lora hashes (computed)")

    plain = re.sub(r"\s*<lora:[^>]+>", "", u_prompt or o_prompt).strip()
    prompt = u_prompt or o_prompt
    if "<lora:" not in prompt:
        tags = " ".join(re.findall(r"<lora:[^>]+>", o_prompt))
        prompt = " ".join(t for t in (prompt, tags) if t)
    negative = u_neg or o_neg
    text = {"parameters": join_params(prompt, negative, settings)}
    if not u_prompt and o_prompt:
        added.insert(0, "prompt")
    # The saver's separate fields, for the ones the upscaled image lacks: read off the
    # merged settings, so they always agree with 'parameters'.
    keys = dict(settings)
    same_model = not keys.get("Model") or keys.get("Model") == of.get("Model", dict(o_set).get("Model"))
    from_merged = {"Prompt": plain, "Negative": negative, "Model": keys.get("Model"),
                   "Checkpoint": of.get("Checkpoint") if same_model else None,
                   "Sampler": keys.get("Sampler"), "Scheduler": keys.get("Schedule type"),
                   "Steps": keys.get("Steps"), "CFG": keys.get("CFG scale"), "Seed": keys.get("Seed"),
                   "Guidance": keys.get("Distilled CFG Scale"), "VAE": keys.get("VAE"),
                   "Text Encoder": (keys.get("Text Encoder") or "").strip('"') or of.get("Text Encoder"),
                   "Lora": of.get("Lora")}
    if any(uf.get(k) for k in SAVER_FIELDS):   # only for images that use the saver's fields
        for k in SAVER_FIELDS:
            if not uf.get(k) and from_merged.get(k):
                text[k] = from_merged[k]
    elif any(of.get(k) for k in SAVER_FIELDS):  # none at all: give it the whole set
        text.update({k: v for k, v in from_merged.items() if v})
    added += [k for k in text if k != "parameters"]
    return ud, text, sorted(set(added), key=added.index)


def write_merged(up_path, ud, text):
    """<dir>/CivitAI-metas/meta-<name>: the upscaled PNG's chunks, its 'parameters'
    replaced by the merged one and the missing saver fields added. Returns the path."""
    out = [ud[:8]]
    for at, ctype, body, size in _chunks(ud):
        kv = _read_text(ctype, body) if ctype in (b"tEXt", b"iTXt", b"zTXt") else None
        if kv and kv[0] == "parameters":
            continue
        if ctype == b"IEND":
            for k, v in text.items():
                out.append(_text_chunk(k, v))
        out.append(ud[at:at + size])
    out_dir = os.path.join(os.path.dirname(os.path.abspath(up_path)), "CivitAI-metas")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "meta-" + os.path.basename(up_path))
    with open(path + ".tmp", "wb") as fh:
        fh.write(b"".join(out))
    os.replace(path + ".tmp", path)
    return path


# Finding an upscaled image's original.
def _png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    return struct.unpack(">II", head[16:24])


def has_gen_info(path):
    """True when the PNG says what made it (a model or LoRAs), so it can serve as an original."""
    try:
        data = open(path, "rb").read()
    except OSError:
        return False
    fields = _text_fields(data)
    if fields.get("Model") or fields.get("Lora"):
        return True
    params = _params_of(path, data, fields) or ""
    return any(k in params for k in ("Model: ", "Model hash: ", "Lora hashes: "))


def loaded_names(path):
    """File names the image's own workflow loaded (Load Image and the like): an upscale
    workflow names the picture it upscaled."""
    fields = _text_fields(open(path, "rb").read())
    names = []
    try:
        g = json.loads(fields.get("prompt") or "{}")
        for n in g.values():
            v = (n.get("inputs") or {}).get("image")
            if "load" in str(n.get("class_type", "")).lower() and isinstance(v, str):
                names.append(v)
    except Exception:
        pass
    try:
        for n in json.loads(fields.get("workflow") or "{}").get("nodes", []):
            wv = n.get("widgets_values")
            if str(n.get("type", "")).startswith("LoadImage") and isinstance(wv, list) and wv and isinstance(wv[0], str):
                names.append(wv[0])
    except Exception:
        pass
    out = []
    for name in names:
        name = name.split(" [")[0].replace("\\", "/")          # "x.png [input]" annotations
        if name not in out:
            out.append(name)
    return out


class Originals:
    """PNGs under the --originals folders (and ComfyUI's input folder), read lazily:
    only the header up front; text and pixels only for files that could match."""

    def __init__(self, dirs):
        self.files = []
        seen = set()
        for d in dirs:
            if not os.path.isdir(d):
                continue
            print(f"looking through {d} ...", flush=True)
            for dirpath, dirnames, files in os.walk(d):
                dirnames[:] = [x for x in dirnames if x != "CivitAI-metas" and not x.startswith(".")]
                for f in files:
                    if f.lower().endswith(".png"):
                        p = os.path.realpath(os.path.join(dirpath, f))
                        if p not in seen:
                            seen.add(p)
                            self.files.append(p)
        self._size, self._sig, self._info = {}, {}, {}
        print(f"{len(self.files)} PNGs to compare against", flush=True)

    def size(self, p):
        if p not in self._size:
            try:
                self._size[p] = _png_size(p)
            except Exception:
                self._size[p] = None
        return self._size[p]

    def info(self, p):
        if p not in self._info:
            self._info[p] = has_gen_info(p)
        return self._info[p]

    def sig(self, p):
        if p not in self._sig:
            try:
                self._sig[p] = _signature(p)[1]
            except Exception:
                self._sig[p] = None
        return self._sig[p]

    def by_name(self, names, up_path):
        for name in names:
            base = os.path.basename(name)
            for p in self.files:
                if os.path.basename(p) == base and not _same_file(p, up_path) and self.info(p):
                    return p
        return None


def _same_file(a, b):
    try:
        if os.path.samefile(a, b):
            return True
        if os.path.getsize(a) != os.path.getsize(b):
            return False
        return open(a, "rb").read() == open(b, "rb").read()
    except OSError:
        return False


def _signature(path):
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
        im.draft("L", (64, 64))
        return w / h, list(im.convert("L").resize((24, 24), Image.BILINEAR).getdata())


def find_original(up_path, pool):
    """up_path's original among pool: the file its workflow loaded if that is there,
    else the picture that looks like it. None (with a message) when there is none."""
    named = pool.by_name(loaded_names(up_path), up_path)
    if named:
        print(f"{up_path}: its workflow loaded {os.path.basename(named)}", flush=True)
        return named
    try:
        uw, uh = _png_size(up_path)
        sig = _signature(up_path)[1]
    except Exception as e:
        print(f"{up_path}: can't read it ({e})")
        return None
    aspect = uw / uh
    shaped = [p for p in pool.files if pool.size(p) and abs(pool.size(p)[0] / pool.size(p)[1] - aspect) / aspect <= 0.02
              and pool.size(p)[0] <= uw and not _same_file(p, up_path)]
    shaped = [p for p in shaped if pool.info(p)]   # only files that say what made them
    if len(shaped) > 50:
        print(f"{up_path}: comparing with {len(shaped)} same-shape originals ...", flush=True)
    scored = []
    for i, p in enumerate(shaped):
        s = pool.sig(p)
        if s is not None:
            scored.append((sum(abs(x - y) for x, y in zip(sig, s)) / len(sig), p))
    scored.sort()
    if not scored or scored[0][0] > 10:
        print(f"{up_path}: no original under --originals looks like it"
              + (f" (closest {scored[0][1]}, difference {scored[0][0]:.1f})" if scored else
                 " (none with the same shape and model info; cropped or outpainted? use --from)"))
        return None
    close = [p for d, p in scored if d - scored[0][0] < 1.5]
    if len(close) > 1:
        # Copies of one picture (a stripped copy next to the original, say): take the
        # one carrying the most text. Different pictures that look alike: ask.
        diff = lambda p, q: sum(abs(x - y) for x, y in zip(pool.sig(p), pool.sig(q))) / len(sig)
        if any(diff(close[0], q) > 0.5 for q in close[1:]):
            print(f"{up_path}: two originals look alike ({close[0]}, {close[1]}); use --from to pick")
            return None
        text = lambda p: sum(len(v) for v in _text_fields(open(p, "rb").read()).values())
        close.sort(key=text, reverse=True)
    return close[0]


def copy_from(orig, up, index, skip=()):
    got = merge_meta(orig, up, index)
    if not got:
        return
    ud, text, added = got
    out = write_merged(up, ud, text)
    print(f"{up}\n  from {orig}\n  -> {out}\n  added: {', '.join(added) or 'nothing (it had it all)'}")
    fix_png(out, index, None, skip,
            out=os.path.join(os.path.dirname(out), "stripped-" + os.path.basename(up)))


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
    ap.add_argument("--from", dest="pairs", nargs=2, action="append", default=[],
                    metavar=("ORIGINAL", "UPSCALED"),
                    help="copy ORIGINAL's generation info (prompt, model, LoRAs, hashes) into a copy of "
                         "UPSCALED, keeping UPSCALED's size, denoise and upscale settings (repeatable)")
    ap.add_argument("--originals", action="append", default=[], metavar="DIR",
                    help="the PNGs given are upscaled: find each one's original under DIR "
                         "(searched recursively) by comparing the pictures, then copy as --from does")
    ap.add_argument("pngs", nargs="*")
    a = ap.parse_args()
    if not a.pngs and not a.pairs:
        ap.error("give PNGs, or --from ORIGINAL UPSCALED")
    idx = {}
    for root in a.models:
        idx.update({k: v for k, v in _index_models(root).items() if k not in idx})
    for orig, up in a.pairs:
        copy_from(orig, up, idx, a.skip)
    # ComfyUI's input folder (next to each --models folder): where Load Image reads from.
    inputs = [os.path.join(os.path.dirname(os.path.abspath(m.rstrip("/"))), "input") for m in a.models]
    if a.originals:
        pool = Originals(a.originals + [d for d in inputs if d not in a.originals])
        for p in a.pngs:
            orig = find_original(p, pool)
            if orig:
                copy_from(orig, p, idx, a.skip)
    else:
        pool = None
        for p in a.pngs:
            if not has_gen_info(p) and loaded_names(p):
                # An upscale (or other rework) of a loaded picture: use that picture's info.
                pool = pool or Originals(inputs)
                orig = pool.by_name(loaded_names(p), p)
                if orig:
                    print(f"{p}: no model info of its own; its workflow loaded {os.path.basename(orig)}")
                    copy_from(orig, p, idx, a.skip)
                    continue
            fix_png(p, idx, a.prompt, a.skip)
