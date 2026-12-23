"""TEST NODE: make LoRA-patched fp8 weights independent of free memory.

ComfyUI streams models that don't fit in memory. The first use of a layer returns the
LoRA-patched weight at full precision; later uses of a layer still in memory return the
copy rounded back to fp8. Which layers stay depends on free memory, so the same settings
can give slightly different images.

mode.txt in this folder picks the behaviour (read on every prompt step, no restart needed):
    off      ComfyUI as it is
    rounded  the first use returns the rounded weight too
    full     patched layers are never reused, so every use is full precision (slower)
Only layers that can vary are touched (see varies()); other checkpoints run as usual.
Unload the models when switching, so no layer is left over from the other mode.
"""
import logging
import os

import torch

import comfy.ops

MODE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mode.txt")
MODES = ("off", "rounded", "full")
NODE_CLASS_MAPPINGS = {}

_seen = {"mtime": None, "mode": "off"}
_original = comfy.ops.resolve_cast_module_with_vbar


def mode():
    try:
        mtime = os.stat(MODE_FILE).st_mtime_ns
        if mtime != _seen["mtime"]:
            with open(MODE_FILE) as f:
                text = f.read().strip().lower()
            _seen.update(mtime=mtime, mode=text if text in MODES else "off")
            logging.info("[Repeatable Weights] mode: %s", _seen["mode"])
    except OSError:
        return "off"
    return _seen["mode"]


def varies(s):
    """True if this layer runs at full precision on first use but from an fp8 copy when reused.

    That is a quantized layer its checkpoint flags full_precision_matrix_mult, or a plain
    fp8 weight with no quantization data. Other quantized layers always use the rounded copy.
    """
    if getattr(s, "_full_precision_mm_config", False):
        return True
    weight = getattr(s, "weight", None)
    return (weight is not None and not isinstance(weight, comfy.ops.QuantizedTensor)
            and weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2))


def resolve(s, dtype, device, bias_dtype, compute_dtype, want_requant, return_weights=True):
    def original(requant):
        return _original(s, dtype, device, bias_dtype, compute_dtype, requant, return_weights=return_weights)

    patched = getattr(s, "weight_lowvram_function", None) is not None
    if not patched or getattr(s, "weight_function", None) or s._prefetch["resident"] or not varies(s):
        return original(want_requant)

    current = mode()
    if current == "full" and getattr(s, "_combined_linear", None) is None:
        if not return_weights:
            s._v_relayout = True  # leave the layer for the forward pass to resolve
            return None
        result = original(want_requant)
        s._v_signature = None  # never counted as already in memory
        return result

    if current == "rounded" and return_weights and not want_requant:
        weight, bias = original(True)
        # The same conversion a layer that was already in memory gets.
        if weight.dtype != dtype:
            weight = weight.to(dtype=dtype)
            if isinstance(weight, comfy.ops.QuantizedTensor):
                weight = weight.dequantize()
        if bias is not None and bias.dtype != bias_dtype:
            bias = bias.to(dtype=bias_dtype)
        return weight, bias

    return original(want_requant)


comfy.ops.resolve_cast_module_with_vbar = resolve
logging.info("[Repeatable Weights] test node active, mode: %s", mode())
