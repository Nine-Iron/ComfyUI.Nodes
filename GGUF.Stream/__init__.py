"""Unet Loader (GGUF, streaming) for ComfyUI.

Loads a GGUF diffusion model so that ComfyUI streams its weights from disk a
layer at a time, as it does for safetensors models, instead of holding the
whole model in memory as ComfyUI-GGUF's Unet Loader (GGUF) does. A GGUF bigger
than free RAM then runs instead of freezing the machine. See gguf_stream.py.

Needs ComfyUI-GGUF installed (its dequantizers are used) and dynamic VRAM on
(ComfyUI's default). LoRAs work on Q4_0 and Q8_0 GGUFs.
"""

import folder_paths


def _gguf_folder():
    # The same "unet_gguf" list ComfyUI-GGUF uses: .gguf files in diffusion_models / unet.
    if "unet_gguf" not in folder_paths.folder_names_and_paths:
        paths, _ = folder_paths.folder_names_and_paths.get("diffusion_models",
                                                            folder_paths.folder_names_and_paths.get("unet", ([], set())))
        folder_paths.folder_names_and_paths["unet_gguf"] = (paths, {".gguf"})


_gguf_folder()


class UnetLoaderGGUFStream:
    CATEGORY = "loaders"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    DESCRIPTION = ("Loads a GGUF diffusion model that ComfyUI streams from disk a layer at a time, like a "
                   "safetensors model, so it need not fit in memory. Needs ComfyUI-GGUF installed. LoRAs work "
                   "on Q4_0 and Q8_0 files.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"unet_name": (folder_paths.get_filename_list("unet_gguf"),)}}

    def load(self, unet_name):
        from .gguf_stream import load_gguf_model
        return (load_gguf_model(folder_paths.get_full_path_or_raise("unet_gguf", unet_name)),)


NODE_CLASS_MAPPINGS = {"UnetLoaderGGUFStream": UnetLoaderGGUFStream}
NODE_DISPLAY_NAME_MAPPINGS = {"UnetLoaderGGUFStream": "Unet Loader (GGUF, streaming)"}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
