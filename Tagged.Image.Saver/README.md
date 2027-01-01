# Tagged Image Saver

A drop-in replacement for **Save Image** that builds the folder/filename from what actually ran:

```
{workflow}/{date}/{sampler}-{scheduler}/{loras}-{steps}-{cfg}-{denoise}-{seed}
```

e.g. `krea2_turbo/2026-11-05/euler-simple/Wackadoodle_Krea2_0.8_inkwash_0.65-8-1-1-123456789_00001_.png`

## Replaces Save Image

Once installed, ComfyUI's own **Save Image** node saves through this one, in every workflow: old ones, API runs, subgraphs and templates. It shows as **Save Image (Tagged Path)** and keeps Save Image's inputs, so existing workflows load unchanged:

- `filename_prefix` is the template. The stock default `ComfyUI` (or empty) means the tagged default layout above; anything else is used as written, with `{tokens}` and ComfyUI's `%tokens%` both filled in. So `krea2-depth/depth` stays `krea2-depth/depth_00001_.png`, but still gets the metadata.
- The other settings (`workflow_name`, `sampler_pick`, metadata, model panel, ...) are there as optional inputs with the same defaults.

ComfyUI doesn't let a custom node take a built-in node's name, so the swap is made in ComfyUI's node table at startup; ComfyUI's own files are not edited. **Preview Image** is not affected. The separate **Save Image (Tagged Path)** node from before still works in workflows that use it, but is hidden from the node search.

Like the stock node, it saves only when its image is new. When nothing upstream changed (the same depth map from the same picture, say), ComfyUI skips the node, so nothing is saved twice; the node keeps showing the image it saved last, even after that file has been moved away.

## Install

Put the `Tagged.Image.Saver` folder in `ComfyUI/custom_nodes/` (or symlink it there) and restart ComfyUI. Hard-refresh the browser so the small frontend script loads. The node is **Save Image (Tagged Path)** under `image`.

## Widgets

| Widget | Default | Notes |
|---|---|---|
| `template` | see above | `/` makes folders. Missing values drop out cleanly. |
| `workflow_name` | `auto` | `auto` = the open workflow's file name, read at queue time. Type anything to override. |
| `sampler_pick` | `nearest` | With several samplers (hires fix, detailer): `nearest` to this node, or `farthest` upstream (the base pass). |
| `lora_name_max` | 40 | Characters kept per LoRA name. |
| `no_lora_text` | `nolora` | What `{loras}` becomes when nothing is active. |
| `ignore_classes` | empty | Comma-separated class-name fragments to skip, e.g. `TagPicker,Sweep`. |
| `metadata` | `essentials + workflow` | What goes into the PNG. See **Metadata** below. |
| `model_panel` | off | Adds a black panel to the right of the saved image listing the checkpoint, LoRAs, VAE and text encoder. See **Model panel** below. |
| `panel_width` | 0 | Panel width in px. 0 = auto (35% of the image width, at least 320). |
| `panel_font_size` | 0 | Panel font size in px. 0 = auto (image height / 40, at least 14). |

The optional `piped_metadata` input takes metadata from another image. See **Piped metadata** below.

Outputs: `images` (passthrough) and `path` (the resolved prefix). The resolved prefix also shows in the node's `last_saved` field after each run.

## Tokens

`{workflow}` `{date}` `{date:yyyy-MM-dd_hhmm}` `{time}` `{sampler}` `{scheduler}` `{steps}` `{cfg}` `{denoise}` `{seed}` `{guidance}` `{model}` `{loras}` `{lora_names}` `{lora_count}` `{width}` `{height}`

ComfyUI's own `%width%`, `%year%` etc. and `%batch_num%` also still work.

## Metadata

Each setting that made the picture is its own PNG text field, so exiftool reads them by name:

| Field | Example |
|---|---|
| `Prompt` / `Negative` | the text actually encoded (including Prompt Generator / LoRA Tag Picker output) |
| `Model` / `Checkpoint` | `copaxTimeless_xivSDXL` / `sdxl1/copaxTimeless_xivSDXL.safetensors` |
| `Sampler` `Scheduler` `Steps` `CFG` `Seed` `Denoise` `Guidance` | from the sampler `sampler_pick` chooses |
| `Size` | `1024x1024` |
| `Lora` | `Psychedelic:0.8, inkwash:0.65/0.5`: only LoRAs that ran, `/clip` when clip strength differs |
| `VAE` | only when a separate VAE loader is used |
| `Text Encoder` | `t5xxl_fp16, clip_l`: the CLIP / T5 / LLM file(s) of each separate text encoder loader (Load CLIP, DualCLIPLoader, the GGUF ones, ...); left out when the checkpoint brings its own. CLIP Vision loaders don't count. exiftool calls it `TextEncoder` |
| `Parameters` | the same data as an A1111 block, for Civitai and Model Preview Popup |

Empty fields are left out.

```
exiftool -Prompt -Model -Sampler -Lora image.png
exiftool -s -Seed -CFG -Steps *.png
exiftool -csv -Model -Lora -Seed -r output/ > runs.csv
```

`metadata` modes:
- `essentials + workflow` (default): the fields above plus `Workflow`, so dragging the image into ComfyUI still loads the workflow.
- `essentials`: the fields only. Smallest file. ComfyUI can't reload the workflow from the image.
- `full (ComfyUI default)`: the fields plus ComfyUI's API graph and workflow. The positive text is stored as `Positive` here, because exiftool also shows ComfyUI's graph as `Prompt`.

## Piped metadata

To keep the original's info when upscaling or reworking a picture, load it with **Load Image with Metadata (Image Saver)** (from the ComfyUI-Image-Saver pack) and connect its `metadata` output to `piped_metadata`. Output from **Edit Metadata** and **Image Saver Metadata** works too.

These also connect to `piped_metadata`:

| From | Notes |
|---|---|
| **LC Save Metadata** (LoneCat) | Everything on it, including `extra_params` and the Civitai link. |
| **LC Pipe** (LoneCat: Pipe In / Edit, Aspect Ratio, Sampler Configure, ...) | Prompts, seed, steps, CFG, sampler, scheduler and denoise. |
| **Image Saver pipe** | The metadata half of the pipe. Its file name settings, `custom`, `clip_skip` and `additional_hashes` are not used. |

LoneCat's nodes carry the size the picture was generated at, so `Size` is the saved image's own size, unless you typed both a width and a height on LC Save Metadata. The model, LoRAs and VAE usually aren't in these pipes and come from this run.

The node then lists everything in that metadata with a checkbox each: prompt, negative, LoRAs, model, hashes, sampler, steps, seed, VAE and whatever else the file holds. All are on by default.

- **On**: the piped value is saved, even when this run has its own.
- **Off**: this run's own value is saved, or nothing if it has none.
- What the piped metadata doesn't have is filled in from this run.

The folder/filename tokens and the model panel use the same values. `Size` is an item like the others, so an upscale records the original's size unless you switch it off.

**Hashes** already in the metadata are kept. A missing model or LoRA hash is worked out from the local file, so the saved image links on Civitai without running `hashes.py` against the original. The first time takes about a minute for a 12 GB model, then it is cached. A hash is left out when its model or LoRA isn't the one being saved, when the file isn't found, when several different files share the name, or for depth models.

The list normally appears as soon as you connect. When the loader can't be reached from the node (it is in another subgraph, or its file name comes from a link), it appears after the first run. The same goes for LoneCat's nodes and the Image Saver pipe. After an Edit Metadata node, the edited values show after the run. Through the HTTP API, `piped_off` takes the names to switch off, comma-separated.

Not carried over, because the loader doesn't pass it on: a LoRA's separate clip strength, and the LoRAs of images that have no `parameters` text (ComfyUI's stock Save Image).

## Civitai copies (hashes.py)

Civitai links a post to the checkpoint and LoRA pages only through their hashes. `hashes.py` writes a copy of each image to `CivitAI-metas/stripped-<name>` next to it. The copy has the same pixels and only the line Civitai needs (Steps, Model, Model hash, Lora hashes). The images you give it are never changed.

```sh
python hashes.py --models ~/ComfyUI/models image.png [more.png ...]
```

To leave models out of the copy, name them with `--skip` (repeatable):

```sh
python hashes.py --models ~/ComfyUI/models --skip 'detail.?tweaker' --skip '^my-lora$' image.png
```

`--skip` takes a regular expression, matched in any case against any part of the checkpoint or LoRA name (no folder or extension). Escape dots and parentheses, and use `^...$` for an exact name. A match is left out of `stripped-<name>` completely, name and hash. If nothing is left to link, no copy is written. Depth ControlNet-LoRAs and depth estimators are always left out.

With `--from` or `--originals`, `--skip` only affects `stripped-<name>`; `meta-<name>` still lists every model.

### Upscaled images that lost the model and LoRAs

An upscale (or any rework) often comes out without the original's model and LoRA info. Copy it back from the original:

```sh
# an upscale made in ComfyUI from a Load Image node: nothing extra needed
python hashes.py --models ~/ComfyUI/models upscaled.png
# you know which original goes with which upscale
python hashes.py --models ~/ComfyUI/models --from original.png upscaled.png [--from o2.png u2.png ...]
# let it find the originals in a folder (searched with its subfolders)
python hashes.py --models ~/ComfyUI/models --originals ~/pictures upscaled/*.png
```

How it finds the original:
1. **By name.** An upscale workflow records the file its Load Image node loaded. If the image has no model info of its own, that file is looked up in ComfyUI's `input` folder (next to `--models`) and in the `--originals` folders.
2. **By picture** (with `--originals`). Among PNGs of the same shape that say which model made them, it picks the one that looks like the upscale. Files without model info are never picked, so a plain copy of the upscale doesn't count.

For each upscaled image this writes two files to `CivitAI-metas/` next to it:
- `meta-<name>`: the upscaled image, with all of its own metadata kept and whatever it lacks added from the original: prompt, negative, model, LoRAs, sampler, steps, seed, VAE, and the model and LoRA hashes (worked out from `--models` when the original had none).
- `stripped-<name>`: the Civitai copy, as above, made from `meta-<name>`.

Nothing about the resize is taken from the original. The upscale keeps its own `Size` (or gets its real pixel size), denoise, hires/upscaler settings, and its own workflow. A value the upscaled image already has is never replaced, so if the upscale pass recorded its own steps or seed, those stay.

The first time a model or LoRA is checksummed it prints `hashing <name> ...`: a 12 GB model takes about a minute, and the result is cached after that.

`--originals` skips an image when no original has the same shape (a crop or an outpaint: use `--from` for those), or when two different pictures match equally well. Identical copies of one picture, such as an earlier `stripped-` copy, count as one, and the copy with the most info is used.

## Model panel

With `model_panel` on, the saved PNG is wider. A black panel is added on the right that lists:

```
Checkpoint
  copaxTimeless_xivSDXL
LoRAs
  Psychedelic  0.8
  inkwash  0.65 / clip 0.5
VAE
  sdxl_vae
Text Encoders
  t5xxl_fp16
  clip_l
```

Only the file on disk gets the panel. The `images` output stays clean for downstream nodes, and the `Size` metadata field keeps the generated size. Long names wrap, and anything past the bottom of the panel is cut off with `…`.

To add the panel to images that are already saved, run `panel.py`. It writes copies to `model-panel/` next to each file with all of the original's metadata kept, and never touches the originals:

```
python panel.py image.png [more.png ...]
python panel.py --width 500 --font-size 22 ~/ComfyUI/output/*.png
```

It reads the models from the Tagged Image Saver fields, A1111 `parameters` (Civitai, Forge), or ComfyUI's graph (stock Save Image), whichever it finds first. Files with no model info are skipped with a message. For images saved before the `Text Encoder` field existed, the text encoder is read from the graph or workflow stored in the image.

## Text encoder on images saved before it was listed

Images saved before the `Text Encoder` field existed still have the text encoder in their stored graph or workflow. `encoder.py` reads it from there. For each image, it writes a copy to `text-encoder/` next to the image. The copy has every original chunk, a `Text Encoder` field, and `Text Encoder: ...` added to `parameters`. Originals are never touched. Pass files or folders (folders are searched with their subfolders):

```
python encoder.py ~/ComfyUI/output
python encoder.py image.png [more.png ...]
```

It reads ComfyUI's API graph (`prompt`) first, then the workflow (`workflow`), and only counts loaders that are switched on and wired to something. It skips images that already have the field, images with no stored graph, and images whose checkpoint brought its own text encoder. Its own `text-encoder/` copies, `CivitAI-metas/` and `model-panel/` are never read as input.

## How it finds things

It reads the executed API prompt (the hidden `PROMPT` input) and walks upstream from this node.

- **Bypassed and muted nodes are never counted**: ComfyUI leaves them out of the prompt.
- **Sampler**: the nearest/farthest node with `sampler_name` plus steps/cfg/seed (KSampler, KSamplerAdvanced, Efficiency, detailers). If there is none, it falls back to `SamplerCustomAdvanced` and takes each value from the nearest upstream piece (`RandomNoise`, `KSamplerSelect`, `BasicScheduler`, `CFGGuider`, `FluxGuidance`).
- **Linked values** (seed from a Seed node, sampler from a selector, strength from a primitive) are followed back to their source.
- **LoRAs**: any upstream node whose outputs include MODEL, CLIP, HOOKS or a `*LORA*` type. Entries are read in chain order (closest to the checkpoint first) from:
  - core `LoraLoader` / `LoraLoaderModelOnly` / hook LoRAs, pysssss, Nunchaku, WanVideo single
  - rgthree Power Lora Loader (`on` respected, separate clip strength shown as `1c0.5`) and Lora Loader Stack
  - Comfyroll `CR LoRA Stack` (`switch_N`), Efficiency `LoRA Stacker` (`lora_count`, simple/advanced) and Efficient Loader
  - Easy-Use `loraStack` (`toggle`, `num_loras`, mode), LoRA Manager (`active` flag), WanVideo multi-select
- LoRAs with `None` selected, toggled off, or at 0 strength are skipped. Folder paths and `.safetensors` are stripped from names.

## Caveats

- A node that only *reads* LoRA names but passes MODEL/CLIP through would be counted. Put its class name in `ignore_classes`.
- Sweep/batch nodes that vary LoRA or strength per image: the path shows the widget values, not each image's value.
- Each path segment is capped at 200 bytes. Over that, it's truncated with a short hash so names stay unique.
- Calls through the HTTP API skip the frontend script, so `auto` becomes `unsaved`. Set `workflow_name` explicitly there.
