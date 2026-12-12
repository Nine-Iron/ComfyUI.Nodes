"""Checkpoint Sweep for ComfyUI.

A controller node: right before each queued run it sets ckpt_name on the
checkpoint loaders and/or unet_name on the diffusion model loaders (Load
Diffusion Model, Unet Loader (GGUF)), either swept through a list (one per
run) or picked at random. The names go into the loaders' own widgets, so the
workflow saved in each image shows what was really used, and a filename prefix
like %CheckpointLoaderSimple.ckpt_name% names the images after it.

With Sampler Sweep and LoRA Strength Sweep also installed, all sweep nodes in
a workflow share one counter and together cover every combination. The model
always changes slowest, so the other settings are swept with each model
loaded once rather than reloading it every run.

Wire it in after a loader (MODEL/CLIP/VAE in, the same out) to sweep that
loader only; with nothing wired in it drives every loader. The sweep itself
happens in the browser (web/checkpoint_sweep.js); on the server the node just
passes everything through.

clip_mode / clips: clip_name on CLIP loaders (Load CLIP, CLIPLoader (GGUF)), with
its own check-box list. Clips change fastest of everything swept: every clip
for each LoRA pick (LoRA Sweep), for each model.

Two model loaders (e.g. Load Diffusion Model and Unet Loader (GGUF)): wire one
into model and the other into model_2. Each run the browser notes which loader
got that run's file (active_input, hidden), and the node passes that loader's
model on through its one model output. Both model inputs are lazy, so only the
chosen loader runs.

Which models: the browser shows a list of every model the loader lists, each
with a check box, and an 'only checked' box above it. Not ticked: every model
is used. Ticked: only the checked ones. The checkpoints / diffusion_models text
boxes are hidden; they hold the same selection as text for the saved workflow.

random_loras: with LoRA Sweep in the workflow, 'same for every checkpoint'
makes it pick its LoRA set (the 'on' LoRAs plus the random fill up to
max_loras, with strengths) once per pass and use it on every checkpoint, so
the checkpoints are compared on the same LoRAs. 'new each run' re-rolls every run.
'off': the LoRA Sweep is left alone entirely (no strengths set, nothing
picked); the LoRA loaders keep whatever they have. (randomize_loras is the old
on/off switch for that: hidden now, kept so saved workflows load in place.)
"""

MODES = ["off", "sweep", "random"]
LORA_MODES = ["off", "new each run", "same for every checkpoint"]


class CheckpointSweep:
    CATEGORY = "loaders"
    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = ("model", "clip", "vae")
    FUNCTION = "passthrough"
    DESCRIPTION = ("Sets the checkpoint (ckpt_name) and/or diffusion model (unet_name) on the loaders "
                   "before each run: 'sweep' steps through the list (one per run), 'random' picks one. "
                   "Several sweep nodes in one workflow share one counter, and the model changes slowest, "
                   "so each model is loaded once. Each model list has an 'only checked' box: off uses every "
                   "model, on uses only the checked ones. Wire a loader's outputs through it to sweep that loader "
                   "only; with nothing wired in it drives every loader. random_loras: with a LoRA Sweep, "
                   "'same for every checkpoint' uses one random LoRA set for every checkpoint of a pass, "
                   "'off' leaves the LoRA Sweep alone.")

    @classmethod
    def INPUT_TYPES(cls):
        # Hidden in the browser: the check-box list below sets it. Older
        # workflows' patterns (sdxl1/*, *juggernaut*) become check marks.
        lists = ("Set by the check-box list: '*' = every model, else the checked names. "
                 "Older patterns (sdxl1/*, *juggernaut*) are turned into check marks.")
        return {
            "required": {
                "enabled": ("BOOLEAN", {"default": True}),
                "checkpoint_mode": (MODES, {"default": "sweep",
                                    "tooltip": "ckpt_name on checkpoint loaders: off (leave it), sweep, or random. "
                                               "Without a checkpoint loader in the workflow it is skipped."}),
                "checkpoints": ("STRING", {"default": "*", "multiline": False, "tooltip": lists}),
                "diffusion_mode": (MODES, {"default": "sweep",
                                   "tooltip": "unet_name on diffusion model loaders (Load Diffusion Model, "
                                              "Unet Loader (GGUF)): off, sweep, or random. Without a "
                                              "diffusion model loader in the workflow it is skipped."}),
                "diffusion_models": ("STRING", {"default": "*", "multiline": False, "tooltip": lists}),
                "random_loras": (LORA_MODES, {"default": "new each run",
                                 "tooltip": "With a LoRA Sweep in the workflow: 'off' leaves it alone (no LoRA "
                                            "strengths changed, nothing picked); 'new each run' picks new random "
                                            "LoRAs (and strengths) every run; 'same for every checkpoint' picks "
                                            "the LoRA set once (the 'on' LoRAs plus the random fill up to "
                                            "max_loras) and uses it on every checkpoint of the pass, then picks "
                                            "a new set when the sweep starts over."}),
                # The old on/off switch, now 'off' in random_loras. Hidden in the
                # browser; kept so saved workflows' values stay in place.
                "randomize_loras": ("BOOLEAN", {"default": True,
                                    "tooltip": "Old switch, replaced by random_loras = off (hidden)."}),
            },
            "optional": {
                "model": ("MODEL", {"lazy": True,
                          "tooltip": "Wire a loader's MODEL output in here (and on) to sweep that "
                                     "loader only. Nothing wired in: every loader."}),
                "clip": ("CLIP", {"tooltip": "The same loader's CLIP output, passed through."}),
                "vae": ("VAE", {"tooltip": "The same loader's VAE output, passed through."}),
                "model_2": ("MODEL", {"lazy": True,
                            "tooltip": "A second loader's MODEL, e.g. Unet Loader (GGUF) next to Load "
                                       "Diffusion Model. Each run the model output is the one from whichever "
                                       "loader got that run's file, and only that loader runs."}),
                "active_input": ("INT", {"default": 0, "min": 0, "max": 2,
                                 "tooltip": "Set by the browser each run (hidden): which model input to pass "
                                            "on. 0 = the first one wired."}),
                # Kept after the older inputs so saved workflows still load in place.
                "clip_mode": (MODES, {"default": "off",
                              "tooltip": "clip_name on CLIP loaders (Load CLIP, CLIPLoader (GGUF)): off (leave "
                                         "it), sweep, or random. Clips change fastest: every clip for each "
                                         "LoRA pick, for each model."}),
                "clips": ("STRING", {"default": "*", "multiline": False, "tooltip": lists}),
            },
        }

    @staticmethod
    def _pick(active_input, linked):
        """The model input to use: the one the browser named, else the first wired."""
        if active_input == 2 and "model_2" in linked:
            return "model_2"
        if active_input == 1 and "model" in linked:
            return "model"
        return linked[0] if linked else None

    def check_lazy_status(self, active_input=0, **kw):
        # Wired-but-not-yet-run lazy inputs arrive as None; unwired ones are absent.
        # Ask only for the chosen model, so the other loader is never run.
        pick = self._pick(active_input, [n for n in ("model", "model_2") if n in kw])
        return [pick] if pick and kw.get(pick) is None else []

    def passthrough(self, model=None, clip=None, vae=None, model_2=None, active_input=0, **_):
        linked = [n for n, v in (("model", model), ("model_2", model_2)) if v is not None]
        pick = self._pick(active_input, linked)
        return (model_2 if pick == "model_2" else model, clip, vae)


NODE_CLASS_MAPPINGS = {"CheckpointSweep": CheckpointSweep}
NODE_DISPLAY_NAME_MAPPINGS = {"CheckpointSweep": "Checkpoint Sweep"}
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
