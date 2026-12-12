"""Krea-2 Depth Control for ComfyUI.

Runs the Krea-2 depth ControlNet-LoRA (Patil/Krea-2-depth-controlnet,
depth-control-lora.safetensors) on ComfyUI's built-in Krea-2 model.

The LoRA works like Flux.1-Depth-dev-lora: the depth map is encoded with the
model's own VAE, and that latent is joined to the noisy latent on the channel
axis at every step (16 + 16 channels, so each 2x2 patch token is 64 + 64 = 128
wide). The file holds two parts:

    first.weight / first.bias    a replacement input layer, 128 wide instead of 64
    blocks.N.<layer>.A / .B      rank-64 LoRA on all 28 blocks (alpha = rank)

This node applies them to a clone of the model:
  - the LoRA pairs go in as ordinary ComfyUI weight patches (renamed to
    lora_down / lora_up), so the strength works like any LoRA's;
  - the input layer is swapped for the wider one with an object patch;
  - a diffusion-model wrapper adds the depth latent to the model input.

The original model is left unchanged, so other branches of a workflow can still
use it without depth.
"""

import logging

import torch
import torch.nn.functional as F

import comfy.lora
import comfy.model_base
import comfy.patcher_extension
import comfy.utils
import folder_paths

LOG = logging.getLogger("Krea2.Depth")
WRAPPER_KEY = "krea2_depth_control"


class DepthInputLayer(torch.nn.Module):
    """Stands in for the model's `first` Linear: [noisy patch ; depth patch] -> features.

    The weights are kept as plain tensors (not parameters) so ComfyUI's loader leaves
    them alone; they are small (6144 x 128) and are moved to the input's device and
    dtype on first use."""

    def __init__(self, weight, bias):
        super().__init__()
        self.w = weight
        self.b = bias
        self._cache = {}

    def forward(self, x):
        key = (x.device, x.dtype)
        if key not in self._cache:
            self._cache = {key: (self.w.to(x.device, x.dtype), self.b.to(x.device, x.dtype))}
        w, b = self._cache[key]
        return F.linear(x, w, b)


def _match(lat, ref):
    """Bring a latent to ref's rank (4D/5D), height/width and device/dtype."""
    lat = lat.to(ref.device, ref.dtype)
    if lat.ndim == 5 and ref.ndim == 4:
        lat = lat[:, :, 0]
    elif lat.ndim == 4 and ref.ndim == 5:
        lat = lat.unsqueeze(2).expand(-1, -1, ref.shape[2], -1, -1)
    if lat.shape[-2:] != ref.shape[-2:]:
        if lat.ndim == 5:
            b, c, t, h, w = lat.shape
            flat = lat.movedim(2, 1).reshape(b * t, c, h, w)
            flat = comfy.utils.common_upscale(flat, ref.shape[-1], ref.shape[-2], "bilinear", "center")
            lat = flat.reshape(b, t, c, *flat.shape[-2:]).movedim(1, 2)
        else:
            lat = comfy.utils.common_upscale(lat, ref.shape[-1], ref.shape[-2], "bilinear", "center")
    return lat


def _make_wrapper(depth):
    """Wrapper for SingleStreamDiT.forward: adds the depth latent to the input channels."""
    warned = [False]

    def wrapper(executor, x, *args, **kwargs):
        d = _match(depth, x)
        if d.shape[-2:] != depth.shape[-2:] and not warned[0]:
            LOG.warning("depth latent %s resized to the generation size %s; "
                        "give the depth image the same size as the latent for exact alignment",
                        tuple(depth.shape[-2:]), tuple(x.shape[-2:]))
            warned[0] = True
        d = comfy.utils.repeat_to_batch_size(d, x.shape[0])
        x = torch.cat([x, d], dim=1)

        # Reference latents (edit mode) are patchified by the same `first` layer,
        # so they need 32 channels too; give them an empty depth half.
        args = list(args)
        if len(args) >= 3 and args[2]:
            args[2] = [torch.cat([r, torch.zeros_like(r)], dim=1) for r in args[2]]
        elif kwargs.get("ref_latents"):
            kwargs["ref_latents"] = [torch.cat([r, torch.zeros_like(r)], dim=1) for r in kwargs["ref_latents"]]
        return executor(x, *args, **kwargs)

    return wrapper


def _lora_choices():
    names = folder_paths.get_filename_list("loras")
    depth = [n for n in names if "depth" in n.lower()]
    return depth + [n for n in names if n not in depth]


class Krea2DepthApply:
    CATEGORY = "conditioning/krea2"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    DESCRIPTION = ("Applies the Krea-2 depth ControlNet-LoRA to a Krea-2 model (Raw or Turbo). "
                   "Feed it a depth map (e.g. Depth Anything V2, near = white) and the model's VAE; "
                   "the generated image follows the depth map's 3D layout. Use a depth image the "
                   "same size as the latent you generate. strength scales the LoRA blocks: below 1 "
                   "follows the depth map more loosely, above 1 more tightly. An optional mask limits "
                   "the depth map to the white area.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE", {"tooltip": "The Krea-2 VAE (qwen_image_vae), used to encode the depth map."}),
                "depth_image": ("IMAGE", {"tooltip": "Depth map, near = white. Same size as the generation."}),
                "lora_name": (_lora_choices(), {"tooltip": "depth-control-lora.safetensors from Patil/Krea-2-depth-controlnet."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                       "tooltip": "LoRA strength: how closely the output follows the depth map."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Where the depth map applies (white = follow the depth map). "
                                             "Outside it the model gets no depth signal. Soft edges blend."}),
            },
        }

    def apply(self, model, vae, depth_image, lora_name, strength, mask=None):
        if not isinstance(model.model, comfy.model_base.Krea2):
            raise ValueError(f"Krea2 Depth Apply needs a Krea-2 model, got {type(model.model).__name__}.")

        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        if "first.weight" not in sd or not any(k.endswith(".A") for k in sd):
            raise ValueError(f"{lora_name} is not a Krea-2 depth ControlNet-LoRA "
                             "(expected first.weight and blocks.N.<layer>.A/.B keys).")

        # get_model_object returns the original layer even while ComfyUI still has an
        # earlier run's patches applied to the shared model.
        first = model.get_model_object("diffusion_model.first")
        if isinstance(first, DepthInputLayer):
            raise ValueError("This model already has Krea2 Depth Apply on it; use only one per model.")
        in_f = first.in_features
        first_w, first_b = sd["first.weight"], sd["first.bias"]
        if first_w.shape[1] != in_f * 2:
            raise ValueError(f"{lora_name}: input layer is {tuple(first_w.shape)}, expected [*, {in_f * 2}].")

        # LoRA blocks -> ComfyUI's generic lora_down / lora_up naming.
        lora = {}
        for k, v in sd.items():
            if k.endswith(".A") or k.endswith(".B"):
                base = "diffusion_model." + k[:-2]
                if k.endswith(".A"):
                    lora[base + ".lora_down.weight"] = v
                    lora[base + ".alpha"] = torch.tensor(float(v.shape[0]))  # trained with alpha = rank
                else:
                    lora[base + ".lora_up.weight"] = v
        n_pairs = sum(1 for k in lora if k.endswith(".lora_down.weight"))
        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        loaded = comfy.lora.load_lora(lora, key_map)
        if len(loaded) != n_pairs:
            raise ValueError(f"{lora_name}: only {len(loaded)} of {n_pairs} LoRA layers matched this model.")

        # Depth map -> normalized latent, in the same space as the model's input.
        depth = vae.encode(depth_image[:, :, :, :3])
        if depth.ndim == 4:  # Krea-2's latent format (Wan 2.1) normalizes [B, C, T, H, W]
            depth = depth.unsqueeze(2)
        depth = model.model.process_latent_in(depth).to("cpu", torch.float32)

        # Mask: scale the depth half of the input per latent pixel. Zero is "no depth
        # information" (the extra input columns contribute nothing), not "a flat wall".
        if mask is not None:
            m2 = mask.reshape(-1, 1, *mask.shape[-2:]).float()
            m2 = F.interpolate(m2, size=depth.shape[-2:], mode="area")
            m2 = comfy.utils.repeat_to_batch_size(m2, depth.shape[0]).unsqueeze(2)  # [B, 1, 1, h, w]
            depth = depth * m2

        m = model.clone()
        m.add_patches(loaded, strength)
        m.add_object_patch("diffusion_model.first",
                           DepthInputLayer(first_w.float(), first_b.float()))
        m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY,
                               _make_wrapper(depth))
        LOG.info("Krea2 depth control: %d LoRA layers at strength %.2f, depth latent %s",
                 len(loaded), strength, tuple(depth.shape))
        return (m,)


from .save_depth import SaveDepthMap  # noqa: E402

NODE_CLASS_MAPPINGS = {"Krea2DepthApply": Krea2DepthApply, "SaveDepthMap": SaveDepthMap}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2DepthApply": "Krea2 Depth Apply", "SaveDepthMap": "Save Depth Map"}
