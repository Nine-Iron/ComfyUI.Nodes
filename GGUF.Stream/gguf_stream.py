"""GGUF diffusion models that stream from disk like safetensors ones.

ComfyUI's dynamic VRAM loading (comfy_aimdo) keeps a model's weights in the
file and copies each layer to the GPU only while it runs, so a 12 GB model runs
on an 8 GB machine. It does this for any tensor whose storage carries
_comfy_tensor_file_slice (where its bytes are in the file), including a
QuantizedTensor's packed data. ComfyUI-GGUF instead loads its own tensor type
through the older, load-it-all model patcher, so a GGUF must fit in memory.

Here a GGUF is memory-mapped the way comfy.utils.load_safetensors maps a
safetensors file. Float tensors (F32, F16, BF16) become plain tensors;
quantized ones (Q4_0, Q8_0, Q4_K, ...) become QuantizedTensors with the
GGUFStreamLayout below, which dequantizes on the GPU right before use. The
model is then built by ComfyUI itself, so it gets the streaming patcher.

Dequantizing reuses ComfyUI-GGUF's dequant.py (it must be installed).
Quantizing (needed when a LoRA is baked into a weight held on the GPU) is done
here for Q4_0 and Q8_0.
"""

import ctypes
import dataclasses
import importlib.util
import logging
import mmap
import os
import threading
import warnings

import torch
import gguf

import comfy.memory_management
import comfy.sd
import comfy.storage
import folder_paths
from comfy_kitchen.tensor import QuantizedLayout, QuantizedTensor, register_layout_class
from comfy_kitchen.tensor.base import BaseLayoutParams

LAYOUT = "GGUFStreamLayout"
Q = gguf.GGMLQuantizationType
FLOAT_TYPES = {Q.F32: torch.float32, Q.F16: torch.float16, Q.BF16: torch.bfloat16}
COMPUTE_DTYPE = torch.bfloat16  # what the quantized weights stand for; ops relabel it as needed


# ------------------------------------------------------------ dequantizing

_dequant = None


def _dequant_module():
    """ComfyUI-GGUF's dequant.py, loaded from wherever that node is installed."""
    global _dequant
    if _dequant is not None:
        return _dequant
    for base in folder_paths.get_folder_paths("custom_nodes"):
        try:
            names = sorted(os.listdir(base))
        except OSError:
            continue
        for name in names:
            path = os.path.join(base, name, "dequant.py")
            try:
                with open(path, encoding="utf-8") as f:
                    if "def dequantize_blocks_Q4_0" not in f.read():
                        continue
            except OSError:
                continue
            spec = importlib.util.spec_from_file_location("_gguf_stream_dequant", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _dequant = mod
            return mod
    raise RuntimeError("GGUF streaming loader: ComfyUI-GGUF must be installed (its dequantizers are used)")


# -------------------------------------------------------------- quantizing

QK = 32  # block size of the legacy quants


CHUNK = 1 << 20  # blocks per pass: keeps float32 temporaries near 128 MB on the 8 GB Orin


def _round_half_away(x):
    """C's roundf (torch.round rounds half to even)."""
    return torch.sign(x) * torch.floor(x.abs() + 0.5)


def _blocks(x, type_size, seed, body):
    """Quantizes x in chunks of blocks with body(b, noise) -> uint8 [n, type_size].
    With a seed, noise is uniform [0, 1) for stochastic rounding, else None."""
    flat = x.reshape(-1, QK)
    out = torch.empty((flat.shape[0], type_size), dtype=torch.uint8, device=x.device)
    gen = None
    if seed is not None and seed is not False:
        gen = torch.Generator(device=x.device)
        gen.manual_seed(int(seed))
    for i in range(0, flat.shape[0], CHUNK):
        b = flat[i:i + CHUNK].float()
        noise = torch.rand(b.shape, generator=gen, device=b.device) if gen is not None else None
        out[i:i + CHUNK] = body(b, noise)
    return out


def quantize_q4_0(x, seed=None):
    """Blocks of 32: float16 scale, then 16 bytes of 4-bit values (low nibbles
    elements 0-15, high nibbles 16-31); as llama.cpp's quantize_row_q4_0.
    With a seed, values round up or down at random in proportion (unbiased), so
    a small change such as a baked-in LoRA survives on average."""
    def body(b, noise):
        mx = b.gather(1, b.abs().argmax(dim=1, keepdim=True))
        d = mx / -8
        inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
        v = b * inv + 8
        v = (v + 0.5).trunc() if noise is None else (v + noise).floor()
        q = v.clamp(0, 15).to(torch.uint8)
        return torch.cat([d.to(torch.float16).view(torch.uint8), q[:, :16] | (q[:, 16:] << 4)], dim=1)
    return _blocks(x, 18, seed, body)


def quantize_q8_0(x, seed=None):
    """Blocks of 32: float16 scale, then 32 int8 values; as quantize_row_q8_0."""
    def body(b, noise):
        d = b.abs().amax(dim=1, keepdim=True) / 127
        inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
        v = b * inv
        v = _round_half_away(v) if noise is None else (v + noise).floor()
        q = v.clamp(-128, 127).to(torch.int8)
        return torch.cat([d.to(torch.float16).view(torch.uint8), q.view(torch.uint8)], dim=1)
    return _blocks(x, 34, seed, body)


QUANTIZERS = {Q.Q4_0: quantize_q4_0, Q.Q8_0: quantize_q8_0}


# ------------------------------------------------------------------ layout

class GGUFStreamLayout(QuantizedLayout):
    """GGML blocks kept as they are in the file: qdata is uint8 [rows, row bytes]."""

    @dataclasses.dataclass(frozen=True)
    class Params(BaseLayoutParams):
        # scale (required by the base class) is a placeholder: GGML blocks carry their own.
        qtype: int = 0

    @classmethod
    def dequantize(cls, qdata, params):
        dq = _dequant_module()
        out = dq.dequantize(qdata, Q(params.qtype), params.orig_shape, dtype=None)
        return out.to(params.orig_dtype)

    @classmethod
    def quantize(cls, tensor, qtype=None, row_bytes=None, stochastic_rounding=None, **kwargs):
        qtype = Q(qtype)
        fn = QUANTIZERS.get(qtype)
        if fn is None:
            raise NotImplementedError(
                f"GGUF streaming loader: cannot re-quantize {qtype.name} weights, which applying a LoRA "
                f"to them needs. Q4_0 and Q8_0 GGUFs work with LoRAs; for {qtype.name}, use ComfyUI-GGUF's loader.")
        blocks = fn(tensor, seed=stochastic_rounding)
        if row_bytes is None:
            _, type_size = gguf.GGML_QUANT_SIZES[qtype]
            row_bytes = tensor.shape[-1] // QK * type_size
        qdata = blocks.reshape(-1, row_bytes)
        params = cls.Params(scale=torch.ones((), device=tensor.device), orig_dtype=tensor.dtype,
                            orig_shape=tuple(tensor.shape), qtype=int(qtype))
        return qdata, params

    @classmethod
    def requantize_kwargs(cls, qtensor):
        return {"qtype": qtensor._params.qtype, "row_bytes": qtensor._qdata.shape[-1]}

    @classmethod
    def get_plain_tensors(cls, qtensor):
        return (qtensor._qdata,)

    @classmethod
    def state_dict_tensors(cls, qdata, params):
        # Saving a model writes plain weights: GGML blocks mean nothing in a safetensors file.
        return {"": cls.dequantize(qdata, params)}


register_layout_class(LAYOUT, GGUFStreamLayout)


# ----------------------------------------------------------------- loading

def _orig_shape(reader, name):
    """The shape ComfyUI-GGUF's converter recorded, for tensors it had to reshape."""
    field = reader.get_field(f"comfy.gguf.orig_shape.{name}")
    if field is None:
        return None
    return tuple(int(field.parts[i][0]) for i in field.data)


def load_gguf_state_dict(path):
    """The GGUF's tensors, memory-mapped and tagged with where they are in the file."""
    reader = gguf.GGUFReader(path)  # header only: tensor data is not read
    arch = reader.get_field("general.architecture")
    arch = str(arch.parts[arch.data[-1]], "utf-8") if arch is not None else None
    tensors = [(t.name, Q(t.tensor_type), [int(v) for v in reversed(t.shape)], int(t.data_offset), int(t.n_bytes),
                _orig_shape(reader, t.name)) for t in reader.tensors]
    del reader
    if arch is None:
        raise ValueError(f"{os.path.basename(path)} has no architecture tag (a stable-diffusion.cpp file?); "
                         "use ComfyUI-GGUF's loader for it")

    file_size = os.path.getsize(path)
    if comfy.memory_management.aimdo_enabled:
        import comfy_aimdo.model_mmap
        model_mmap = comfy_aimdo.model_mmap.ModelMMAP(path)
        handle = model_mmap.get_file_handle()
        mv = memoryview((ctypes.c_uint8 * file_size).from_address(model_mmap.get()))
    else:
        # No dynamic VRAM: a plain read-only mmap (the model is then loaded whole).
        handle = open(path, "rb")
        model_mmap = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        mv = memoryview(model_mmap)
    lock = threading.Lock()

    sd = {}
    for name, qtype, shape, offset, size, orig in tensors:
        if offset + size > file_size:
            raise ValueError(f"{os.path.basename(path)}: tensor {name} runs past the end of the file (incomplete download?)")
        dtype = FLOAT_TYPES.get(qtype, torch.uint8)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given buffer is not writable")  # read-only by design
            raw = torch.frombuffer(mv[offset:offset + size], dtype=dtype)
        storage = raw.untyped_storage()
        storage._comfy_tensor_file_slice = comfy.memory_management.TensorFileSlice(handle, lock, offset, size)
        storage._comfy_tensor_mmap_refs = (model_mmap, mv)

        if qtype in FLOAT_TYPES:
            sd[name] = raw.view(orig or shape)
            continue
        if qtype not in _dequant_module().dequantize_functions:
            raise ValueError(f"{os.path.basename(path)}: tensor {name} is {qtype.name}, which ComfyUI-GGUF cannot dequantize")
        block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
        row_bytes = shape[-1] // block_size * type_size
        if shape[-1] % block_size or size % row_bytes:
            raise ValueError(f"{os.path.basename(path)}: tensor {name} {shape} does not split into {qtype.name} blocks")
        params = GGUFStreamLayout.Params(scale=torch.ones(()), orig_dtype=COMPUTE_DTYPE,
                                         orig_shape=tuple(orig or shape), qtype=int(qtype))
        sd[name] = QuantizedTensor(raw.view(-1, row_bytes), LAYOUT, params)

    comfy.storage.annotate_state_dict(sd, path)
    return sd, arch


def load_gguf_model(path):
    if not comfy.memory_management.aimdo_enabled:
        logging.warning("GGUF streaming loader: dynamic VRAM is off (--disable-dynamic-vram?), so this model "
                        "is loaded whole, as ComfyUI-GGUF's loader would")
    sd, arch = load_gguf_state_dict(path)
    model = comfy.sd.load_diffusion_model_state_dict(sd)
    if model is None:
        raise RuntimeError(f"GGUF streaming loader: could not detect the model type of {os.path.basename(path)} "
                           f"(architecture {arch!r})")
    model.cached_patcher_init = (load_gguf_model, (path,))
    return model
