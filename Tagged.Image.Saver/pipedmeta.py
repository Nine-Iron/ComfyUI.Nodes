"""Metadata piped into the Tagged Image Saver from "Load Image with Metadata" and the like.

Takes ComfyUI-Image-Saver's METADATA object, or the dict behind its IMAGESAVER_PIPE, LoneCat's
LC_SAVE_META (LC Save Metadata) or LC_PIPE. Each becomes an ordered list of (name, value) items,
one checkbox each on the node. Ticked items replace this run's values, unticked ones don't;
what the source lacks comes from this run. No ComfyUI imports, so it can be tested alone.
"""
from __future__ import annotations

import json
import logging
import re

try:
    from .hashes import SETTINGS_LINE, hash_fields, skipped
    from .pathbuilder import a1111_value, as_float, fmt_num, format_lora_field, model_stem
except ImportError:  # run outside the package
    from hashes import SETTINGS_LINE, hash_fields, skipped
    from pathbuilder import a1111_value, as_float, fmt_num, format_lora_field, model_stem

log = logging.getLogger("TaggedImageSaver")

PROMPT, NEGATIVE, LORAS = "Prompt", "Negative", "LoRAs"
_LORA_TAG = re.compile(r"<lora:([^:>]+)(?::([^:>]*))?[^>]*>")
_KEY = re.compile(r"\s*([A-Za-z][\w /().-]*?):\s*")
_NEXT = re.compile(r",\s*[A-Za-z][\w /().-]*?:\s")

# PNG field <- settings key(s)
_FIELD_KEYS = [("Sampler", ("Sampler",)), ("Scheduler", ("Schedule type", "Scheduler")),
               ("Steps", ("Steps",)), ("CFG", ("CFG scale",)), ("Seed", ("Seed",)),
               ("Denoise", ("Denoising strength",)), ("Guidance", ("Distilled CFG Scale",)),
               ("Size", ("Size",)), ("VAE", ("VAE",)), ("Text Encoder", ("Text Encoder",))]
# {token} <- PNG field
_TOKENS = {"sampler": "Sampler", "scheduler": "Scheduler", "steps": "Steps", "cfg": "CFG",
           "denoise": "Denoise", "seed": "Seed", "guidance": "Guidance", "model": "Model"}
_NUMERIC = ("Steps", "CFG", "Denoise", "Guidance")


# --- reading -------------------------------------------------------------
def split_settings(line):
    """'Steps: 8, Hashes: {"a": "b"}, ...' -> [(key, raw value)]; JSON and quoted values whole."""
    out, pos, decoder = [], 0, json.JSONDecoder()
    while pos < len(line):
        m = _KEY.match(line, pos)
        if not m:
            break
        key, pos = m.group(1).strip(), m.end()
        if line[pos:pos + 1] in ("{", "[", '"'):
            try:
                _, end = decoder.raw_decode(line, pos)
                out.append((key, line[pos:end]))
                comma = line.find(",", end)
                pos = len(line) if comma < 0 else comma + 1
                continue
            except ValueError:
                pass
        nxt = _NEXT.search(line, pos)
        end = nxt.start() if nxt else len(line)
        out.append((key, line[pos:end].strip()))
        pos = end + 1
    return out


def split_params(params):
    """A1111 text -> (prompt with its LoRA tags, negative, [(key, raw value)])."""
    text = (params or "").strip("\n")
    at = 0 if text.startswith("Steps: ") else text.rfind("\nSteps: ")
    if at < 0:
        last = text.rfind("\n") + 1
        at = last if re.match(SETTINGS_LINE, text[last:]) else len(text)
    head, line = text[:at], text[at:].strip()
    parts = re.split(r"(?:^|\n)Negative prompt:\s?", head, maxsplit=1)
    return (parts[0].strip(), parts[1].strip() if len(parts) > 1 else "",
            split_settings(line.replace("\n", " ")))


def loras_in(prompt):
    return [{"name": m.group(1).strip(), "model": 1.0 if (s := as_float(m.group(2))) is None else s, "clip": None}
            for m in _LORA_TAG.finditer(prompt or "")]


def strip_tags(prompt):
    return re.sub(r"[ \t]*<lora:[^>]+>", "", prompt or "").strip()


def _items(positive, negative, settings):
    out = [(PROMPT, strip_tags(positive)), (NEGATIVE, (negative or "").strip()),
           (LORAS, format_lora_field(loras_in(positive)))]
    seen = {k for k, _ in out}
    for key, value in settings:
        value = "" if value is None else str(value).strip()
        if key not in seen:
            seen.add(key)
            out.append((key, value))
    return [(k, v) for k, v in out if v]


def _plain(source, *keys):
    """The first of these keys that holds text or a number, as text. Pipes also carry models,
    images and conditioning, which are never metadata."""
    for key in keys:
        value = source.get(key)
        if isinstance(value, (str, int, float)) and not isinstance(value, bool) and str(value).strip():
            return fmt_num(value).strip()
    return ""


def _positive(text):
    """'' for the 0 and -1 that mean "not set" in these pipes."""
    number = as_float(text)
    return "" if number is not None and number <= 0 else text


def _lc_save_meta(meta):
    """LC Save Metadata. Its settings line is read whole, for extra_params and Civitai resources."""
    positive, negative = _plain(meta, "positive"), _plain(meta, "negative")
    text = _plain(meta, "parameters")
    for start in (positive, "Negative prompt: " + negative if negative else ""):
        if start and text.startswith(start):
            text = text[len(start):].lstrip("\n")
    # Its Size is the generation size unless typed in; LC Save Image writes the saved size too.
    size = [_positive(_plain(meta, k)) for k in ("width_override", "height_override")]
    settings = [(k, v) for k, v in split_settings(text.replace("\n", " ")) if k not in ("Size", "Model")]
    models = ", ".join(model_stem(m.strip()) for m in _plain(meta, "models").split(",") if m.strip())
    return positive, negative, settings + [("Size", "x".join(size) if all(size) else ""), ("Model", models)]


def _lc_pipe(pipe):
    """LoneCat's workflow pipe. 'positive' and 'negative' are conditioning here, not text."""
    seed = _plain(pipe, "seed")
    return _plain(pipe, "positive_prompt"), _plain(pipe, "negative_prompt"), [
        ("Steps", _positive(_plain(pipe, "total_steps", "steps"))),
        ("Sampler", _plain(pipe, "sampler_name", "sampler")),
        ("Schedule type", _plain(pipe, "scheduler", "scheduler_name")),
        ("CFG scale", _positive(_plain(pipe, "cfg_1", "cfg"))), ("Seed", "" if seed.startswith("-") else seed),
        ("Denoising strength", _positive(_plain(pipe, "denoise")))]


def _imagesaver_pipe(pipe):
    """Image Saver's own pipe: the inputs of its metadata node, 'unknown' being the unset prompt."""
    config = pipe.get("metadata_config")
    config = config if isinstance(config, dict) else {}
    text = lambda key: "" if _plain(config, key) == "unknown" else _plain(config, key)
    size = [_positive(_plain(config, k)) for k in ("width", "height")]
    return text("positive"), text("negative"), [
        ("Steps", _plain(config, "steps")), ("Sampler", _plain(config, "sampler_name")),
        ("Schedule type", _plain(config, "scheduler_name")), ("CFG scale", _plain(config, "cfg")),
        ("Seed", _plain(config, "seed_value", "seed")), ("Size", "x".join(size) if all(size) else ""),
        ("Model", model_stem(_plain(config, "modelname"))), ("Denoising strength", _plain(config, "denoise"))]


def _source(metadata):
    """(positive, negative, settings) of whatever was piped in, or None."""
    if metadata is None:
        return None
    if isinstance(metadata, dict):
        if metadata.get("_type") == "LC_SAVE_META":
            return _lc_save_meta(metadata)
        return _imagesaver_pipe(metadata) if "metadata_config" in metadata else _lc_pipe(metadata)
    params = getattr(metadata, "a111_params", "") or ""
    if params.strip():
        return split_params(params)
    get = lambda name: getattr(metadata, name, None)
    size = f"{get('width')}x{get('height')}" if get("width") and get("height") else ""
    return (get("positive") or "", get("negative") or "", [
        ("Steps", get("steps")), ("Sampler", get("sampler_name")),
        ("Schedule type", get("scheduler_name")), ("CFG scale", get("cfg")), ("Seed", get("seed")),
        ("Size", size), ("Model", get("modelname")), ("Denoising strength", get("denoise"))])


def items_from(metadata):
    """[(name, value)] for everything the piped metadata holds."""
    source = _source(metadata)
    return _items(*source) if source else []


def items_from_preview(data):
    """The same list from ComfyUI-Image-Saver's /image_saver/image_metadata reply, before a run."""
    if (data.get("parameters") or "").strip():
        return _items(*split_params(data["parameters"]))
    if data.get("source") != "workflow":
        return []
    rows = {str(k): str(v) for k, v in data.get("rows") or []}
    order = [("Steps", "Steps"), ("Sampler", "Sampler"), ("Schedule type", "Scheduler"), ("CFG scale", "CFG scale"),
             ("Seed", "Seed"), ("Size", "Image size"), ("Model", "Model"), ("Denoising strength", "Denoising strength")]
    return _items(rows.get("Positive", ""), rows.get("Negative", ""), [(k, rows.get(r)) for k, r in order])


def parse_off(text):
    """Unticked item names: a JSON list (what the node stores) or comma-separated names."""
    text = text.strip() if isinstance(text, str) else ""
    if not text:
        return set()
    try:
        got = json.loads(text)
        if isinstance(got, list):
            return {str(x) for x in got}
    except ValueError:
        pass
    return {x.strip() for x in text.split(",") if x.strip()}


# --- merging -------------------------------------------------------------
def _stem(value):
    return model_stem(value.strip('"')) if value else ""


def _hash_entries(value):
    return [e.strip() for e in (value or "").strip().strip('"').split(",") if e.strip()]


def _hashes_dict(settings):
    try:
        got = json.loads(settings.get("Hashes") or "{}")
        return got if isinstance(got, dict) else {}
    except ValueError:
        return {}


def _drop_foreign_hashes(settings, piped_model, piped_loras, loras):
    """Hashes that belong to a piped model or LoRA which isn't the one being saved go."""
    other_model = bool(piped_model) and _stem(settings.get("Model")) != _stem(piped_model)
    if other_model:
        settings.pop("Model hash", None)
    gone = {l["name"].lower() for l in piped_loras} - {model_stem(l["name"]).lower() for l in loras}
    if settings.get("Lora hashes") and gone:
        kept = [e for e in _hash_entries(settings["Lora hashes"])
                if e.split(":")[0].strip().lower() not in gone]
        settings["Lora hashes"] = '"' + ", ".join(kept) + '"' if kept else ""
    table = _hashes_dict(settings)
    kept = {k: v for k, v in table.items()
            if not (other_model and k == "model") and k.split(":", 1)[-1].lower() not in gone}
    if len(kept) != len(table):
        settings["Hashes"] = json.dumps(kept, separators=(",", ":")) if kept else ""


def add_missing_hashes(settings, loras, off, find):
    """Fill in 'Model hash' / 'Lora hashes' from the local files. find(name, kind) -> (relative
    name, path), kind 'model' or 'lora', or (None, None). Unticked hashes stay out."""
    if "Hashes" in off:
        return
    table = _hashes_dict(settings)
    model = _stem(settings.get("Model"))
    if model and not settings.get("Model hash") and "Model hash" not in off and "model" not in table \
            and not skipped(model):
        got = hash_fields(find(model, "model")[1], [])
        if got:
            settings["Model hash"] = got["Model hash"]
        else:
            log.warning("TaggedImageSaver: no hash for model %r (file not found)", model)
    if "Lora hashes" in off:
        return
    entries = _hash_entries(settings.get("Lora hashes"))
    have = {e.split(":")[0].strip().lower() for e in entries} | {k.split(":", 1)[-1].lower() for k in table}
    names = list(dict.fromkeys(model_stem(l["name"]) for l in loras))
    for name in names:
        if name.lower() in have or skipped(name):
            continue
        got = hash_fields(None, [(name, find(name, "lora")[1])]).get("Lora hashes")
        if got:
            entries += _hash_entries(got)
        else:
            log.warning("TaggedImageSaver: no hash for LoRA %r (file not found)", name)
    if entries:
        settings["Lora hashes"] = '"' + ", ".join(entries) + '"'


def _with_hash_after_model(settings):
    """Steps first (readers find the settings line by it), 'Model hash' right after 'Model'."""
    out = []
    for key, value in sorted(settings.items(), key=lambda kv: kv[0] != "Steps"):
        if key == "Model hash" and settings.get("Model"):
            continue
        out.append((key, value))
        if key == "Model" and value and settings.get("Model hash"):
            out.append(("Model hash", settings["Model hash"]))
    return [(k, v) for k, v in out if v]


def merge(metadata, off, info, run_fields, find):
    """(PNG fields, overrides for build_prefix) from the piped metadata and this run's own
    fields, or None when nothing useful was piped in."""
    source = _source(metadata)
    if not source or not _items(*source):
        return None
    positive, negative, raw = source
    piped = dict(_items(*source))
    kept = {k: v for k, v in piped.items() if k not in off}
    run = split_params((run_fields or {}).get("parameters", ""))
    run_settings = dict(run[2])

    # Settings: ticked piped ones, then whatever this run knows that isn't covered.
    settings = {k: v for k, v in kept.items() if k not in (PROMPT, NEGATIVE, LORAS)}
    has_scheduler = "Schedule type" in settings or "Scheduler" in settings
    for key, value in run_settings.items():
        if key in settings:
            continue
        if key == "Schedule type" and (has_scheduler or "Sampler" in kept
                                       and not {"Schedule type", "Scheduler"} & off):
            continue        # the piped sampler name already says it ("DPM++ 2M Karras")
        if key == "Model" and "Model hash" in settings and "Model" not in piped:
            continue        # a hash without a name: not this run's model
        settings[key] = value

    piped_loras = loras_in(positive)
    loras = piped_loras if LORAS in kept else list((info or {}).get("loras") or [])
    _drop_foreign_hashes(settings, piped.get("Model"), piped_loras, loras)
    try:
        add_missing_hashes(settings, loras, off, find)
    except Exception:
        log.exception("TaggedImageSaver: hashing failed, saving without the missing hashes")

    prompt = kept.get(PROMPT, (run_fields or {}).get("Prompt", ""))
    negative = kept.get(NEGATIVE, (run_fields or {}).get("Negative", ""))
    if PROMPT in kept and LORAS in kept:
        tagged = positive       # word for word, tags where they were
    else:
        tags = " ".join(f"<lora:{model_stem(l['name'])}:{fmt_num(l['model'])}>" for l in loras)
        tagged = " ".join(t for t in (prompt, tags) if t)

    # The separate PNG fields and the path are read off the merged result, so they agree.
    model = (settings.get("Model") or "").strip('"')
    from_run = "Model" not in kept
    checkpoint = (run_fields or {}).get("Checkpoint") if from_run else find(_stem(model), "model")[0]
    fields = {"Prompt": prompt, "Negative": negative, "Model": _stem(model), "Checkpoint": checkpoint}
    for field, keys in _FIELD_KEYS:
        value = next((settings[k] for k in keys if settings.get(k)), "").strip('"')
        if field in _NUMERIC and as_float(value) is not None:
            value = fmt_num(as_float(value))
        fields[field] = value
    # ComfyUI's own sampler names where the object has them ("DPM++ 2M Karras" -> dpmpp_2m, karras).
    name = getattr(metadata, "sampler_name", "") or ""
    if "Sampler" in kept and name and name != fields["Sampler"]:
        fields["Sampler"] = name
        if not fields["Scheduler"] and not {"Schedule type", "Scheduler"} & off:
            fields["Scheduler"] = getattr(metadata, "scheduler_name", "") or ""
    fields["Lora"] = format_lora_field(loras)

    params = [tagged]
    if negative:
        params.append("Negative prompt: " + negative)
    params.append(", ".join(f"{k}: {_requote(v)}" for k, v in _with_hash_after_model(settings)))
    fields["parameters"] = "\n".join(p for p in params if p)

    order = ["Prompt", "Negative", "Model", "Checkpoint", "Sampler", "Scheduler", "Steps", "CFG", "Seed",
             "Denoise", "Guidance", "Size", "Lora", "VAE", "Text Encoder", "parameters"]
    fields = {k: fields[k] for k in order if fields.get(k)}
    overrides = {"fields": {t: fields[f] for t, f in _TOKENS.items() if fields.get(f)}, "loras": loras}
    return fields, overrides


def _requote(value):
    return value if value[:1] in ('"', "{", "[") else a1111_value(value)
