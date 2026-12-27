# ComfyUI.Nodes

Small tools for working with models and prompts in [ComfyUI](https://github.com/comfyanonymous/ComfyUI):

| Folder | What it is | What it does |
| --- | --- | --- |
| [`Lora.Tag.Picker/`](#lora-tag-picker) | Custom node | Reads the training tags out of the LoRAs you have loaded and adds the ones you pick to your prompt. |
| [`Prompt.Generator/`](#prompt-generator) | Custom nodes | Makes random prompts, from wildcard templates or by asking a language model (Claude, ChatGPT, or a local server). |
| [`Model.Preview.Popup/`](#model-preview-popup) | Frontend extension (no nodes) | Shows a large preview popup when you hover a model in the Model Library sidebar, with the prompt and settings each preview was made with, and lets you hide base models you don't use. |
| [`Checkpoint.Sweep/`, `Sampler.Sweep/`, `Lora.Sweep/`](#sweeps) | Custom nodes | Change the checkpoint, sampler settings or LoRA strengths on every run of a batch, through every combination or at random. |
| [`Image.Recall/`](#image-recall) | Custom nodes + subgraph | Drop an image anywhere: a subgraph reloads the checkpoint, LoRAs, prompts and settings it was made with, lists them for editing, and outpaints, upscales, or both. |
| [`Krea2.Depth/`](#krea2-depth) | Custom nodes | Runs the Krea-2 depth ControlNet-LoRA on ComfyUI's built-in Krea-2, so a generation follows the 3D layout of an image you give it. Save Depth Map saves numbered depth maps and never the same one twice. |
| [`Queue.Editor/`](#queue-editor) | Sidebar tab + frontend-only node | Lists the running job and every waiting job. Change a waiting job's settings (seed, steps, prompt, checkpoint...), add or remove LoRAs, drag jobs into a new order, duplicate or delete them, or set one value on all of them. |
| [`moFlo/`](#moflo) | Command-line tool (Go) | Downloads the models you have liked on Civitai, with preview images, skipping anything you already have. |

Each one works on its own, and they work well together: moFlo saves previews, their generation settings, and base-model tags in the layout Model Preview Popup reads, and LoRA Tag Picker reads the tags inside the LoRAs it downloads.

## Contents

- [Requirements](#requirements)
- [Install](#install)
- [LoRA Tag Picker](#lora-tag-picker)
- [Prompt Generator](#prompt-generator)
- [Model Preview Popup](#model-preview-popup)
- [Sweeps](#sweeps)
- [Image Recall](#image-recall)
- [Krea2 Depth](#krea2-depth)
- [GGUF Stream](#gguf-stream)
- [Queue Editor](#queue-editor)
- [moFlo](#moflo)
- [HTTP routes](#http-routes)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## Requirements

- **ComfyUI pieces:** a recent ComfyUI with the new frontend (the Model Library sidebar and DOM widgets). Nothing else to install: they use only the Python standard library and what ComfyUI already ships. The exception is GGUF Stream, which needs [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) installed.
- **moFlo:** Go 1.21 or later to build it (standard library only), and a Civitai API key.

## Install

The repository holds several independent folders, so do not clone it straight into `custom_nodes/`. Clone it anywhere, then copy or symlink the folders you want:

```sh
git clone https://github.com/Nine-Iron/ComfyUI.Nodes.git
cd ComfyUI.Nodes

cp -r Lora.Tag.Picker     ~/ComfyUI/custom_nodes/
cp -r Prompt.Generator    ~/ComfyUI/custom_nodes/
cp -r Model.Preview.Popup ~/ComfyUI/custom_nodes/
cp -r Checkpoint.Sweep Sampler.Sweep Lora.Sweep ~/ComfyUI/custom_nodes/
cp -r Image.Recall Tagged.Image.Saver Lora.Tag.Picker ~/ComfyUI/custom_nodes/   # the Image Recall subgraph uses all three
cp -r Krea2.Depth         ~/ComfyUI/custom_nodes/
cp -r GGUF.Stream         ~/ComfyUI/custom_nodes/   # needs ComfyUI-GGUF too
cp -r Queue.Editor        ~/ComfyUI/custom_nodes/
```

To pick up updates with a `git pull`, symlink instead of copying:

```sh
ln -s "$PWD/Lora.Tag.Picker" ~/ComfyUI/custom_nodes/Lora.Tag.Picker
```

Restart ComfyUI and reload the browser tab. The Python side is only read at startup; the JavaScript side is only read when the page loads.

## LoRA Tag Picker

A node that sits after your LoRA loaders. It finds every LoRA loaded upstream, reads the training tags embedded in each `.safetensors` file, shows them as clickable chips, and appends or prepends the active ones to your prompt when you queue.

### Usage

1. Add **LoRA Tag Picker** (category `loaders`).
2. Connect `model` and/or `clip` from the end of your LoRA chain. Both are passed through unchanged, so the node can sit inline.
3. Type your prompt in the node's text box and wire the `text` output to your text encoder.
4. Click chips to turn tags on or off. Your choices are saved with the workflow.

| Input | Default | Notes |
| --- | --- | --- |
| `text` | | Your prompt. Active tags are added to it. |
| `tag_position` | `after prompt` | `after prompt` or `before prompt`. |
| `model`, `clip` | | Optional. Passed through; used to find the LoRAs upstream. |
| `max_tags` | `8` | Most tags one LoRA shows up front (1 to 40). The rest stay behind "+N more". |

| Output | Notes |
| --- | --- |
| `model`, `clip` | The inputs, unchanged. |
| `text` | Your prompt with the active tags added. |
| `tags` | Only the active tags, comma-separated. |

Each LoRA gets its own block of chips, in the order the LoRAs are loaded, with the number of training images when the file records it. Each chip shows its coverage; hover it for the details. Up to three trigger tags per LoRA are on by default; everything else is off until you click it. The node only stores the chips you changed, so a LoRA you swap in later starts from its own defaults.

Tags already present in your prompt are not added a second time, and a tag shared by two LoRAs is added once. Bypassed or muted loaders are skipped. Any upstream node with a `MODEL` or `CLIP` output and a widget whose name contains `lora` counts as a loader, which covers the built-in loaders and most multi-LoRA loader nodes (including ones whose entries can be switched off). The node re-checks the graph every second, so rewiring or changing a LoRA updates the chips without a refresh.

### How tags are ranked

Tags are ranked by coverage: the share of training images whose caption contained the tag. Spelling variants (`long_hair`, `Long Hair`) are merged.

| Tier | Rule | In the UI |
| --- | --- | --- |
| trigger | The tag matching the kohya dataset folder token (`<repeats>_<token> <class>`) or the file's declared trigger phrase (`modelspec.trigger_phrase`). When the file names neither, every tag with coverage of 90% or more. | Shown first; up to three on by default |
| common | Coverage of 25% or more | Shown, off by default |
| rare | Everything else | Hidden behind "+N more" |

When a file records no image count, coverage is measured against the most used tag instead, and the chip tooltip says so. A stray dataset folder with under a tenth of the images of the biggest one is ignored, so a single extra image does not turn all its tags into triggers. At most 40 tags per LoRA are sent to the UI.

**Sentence captions.** LoRAs trained on prose captions (as written by captioning models) record dozens of comma-split sentence fragments instead of tags. The node detects this and condenses them: the phrase the first caption opens with becomes the trigger if at least 90% of captions open with it, and the rest is reduced to the most common content words. The LoRA's block says when this happened.

A LoRA shows no tags if its author stripped the metadata, if it was trained without captions, or if it is not a `.safetensors` file. The node says which. If it has no tags but its dataset folder name is recorded, the folder token is offered as a guess.

### API use

When a workflow is queued without the web UI, the node walks the prompt graph itself and applies the same defaults (the first triggers, limited by `max_tags`) plus any saved overrides. The tag data is also available over HTTP; see [HTTP routes](#http-routes).

## Prompt Generator

Two nodes in the `prompt` category that output a prompt string to wire into your text encoder. Chain them to have a template supply the idea and a language model polish it.

### Random Prompt (Template)

Fills a template from word lists. Instant, uses no GPU memory, and the same seed always gives the same prompt.

| Input | Notes |
| --- | --- |
| `theme` | A built-in template (`scene`, `portrait`, `landscape`, `fantasy`, `dark fantasy`, `sci-fi`, `cyberpunk`, `photo`), `random` to pick one, or `custom (use template)`. |
| `template` | Your own template. Used alone with `custom`; with another theme it is added after the themed prompt. |
| `seed` | Same seed, same prompt. |
| `prefix`, `suffix` | Optional. Expanded the same way and put before and after. |

Template syntax:

| Syntax | Result |
| --- | --- |
| `{a\|b\|c}` | Picks one |
| `{2$$a\|b\|c}` | Picks two, joined with `, ` |
| `__subject__` | A random line from `wildcards/subject.txt` |
| `__folder/name__` | A wildcard file in a subfolder |

Choices and wildcards can be nested. Wildcard files are plain text, one option per line, with `#` for comments. They are looked up in `ComfyUI/wildcards/`, then `ComfyUI/models/wildcards/`, then the node's own `wildcards/` folder, first match wins, so you can override a bundled list by putting a file of the same name in either of the first two. The bundled shared lists are `camera`, `color`, `lighting`, `mood`, `quality`, `setting`, `style`, `subject`, and `weather`. Each theme except `scene` also has its own folder of lists (`portrait/`, `landscape/`, `fantasy/`, `dark-fantasy/`, `sci-fi/`, `cyberpunk/`, `photo/`), for example `__sci-fi/cosmic__` for black holes, twin suns and extra moons; override one with a file at the same path, such as `ComfyUI/wildcards/sci-fi/cosmic.txt`. A missing wildcard is replaced by its name and reported in the console. Edited files are picked up without a restart.

### LLM Prompt

Has a language model write a prompt, or rewrite one wired into `seed_prompt` (for example from Random Prompt).

| Input | Default | Notes |
| --- | --- | --- |
| `provider` | `anthropic` | `anthropic` (Claude), `openai` (ChatGPT), or `openai_compatible` (llama.cpp server, Ollama, LM Studio, OpenRouter, ...). |
| `model` | blank | Blank uses `claude-haiku-5-5` for anthropic, `gpt-4o-mini` for openai, and the server's own model for openai_compatible (Ollama needs a name). |
| `base_url` | blank | Blank uses the provider's address; for openai_compatible the default is `http://127.0.0.1:8080/v1`. For Ollama use `http://127.0.0.1:11434/v1`. |
| `idea` | blank | What the image should be about. Blank lets the model choose. |
| `style` | | `natural sentences` (Flux, Qwen, Krea, SD3) or `comma tags` (SD 1.5, SDXL, Pony). |
| `temperature` | `1.0` | 0 to 2. Capped at 1.0 for Anthropic, whose range is 0 to 1. |
| `max_tokens` | `300` | 32 to 4000. |
| `timeout` | `120` | Seconds to wait for an answer, 5 to 900. |
| `seed` | | A new seed asks for a new prompt. ComfyUI reuses the last answer while every input stays the same. |
| `seed_prompt` | | Optional input. A prompt to rewrite and enrich. |

The reply is cleaned of preambles, quotes, code fences, and `<think>` blocks before it is output.

API keys are never typed into the node, because workflows are saved inside every image. Set them in the environment ComfyUI runs in, or copy `keys.example.json` to `keys.json` in the node folder and fill it in:

| Provider | Environment variable | `keys.json` field |
| --- | --- | --- |
| anthropic | `ANTHROPIC_API_KEY` | `anthropic` |
| openai | `OPENAI_API_KEY` | `openai` |
| openai_compatible | `OPENAI_COMPATIBLE_API_KEY` (optional) | `openai_compatible` |

The environment variable wins when both are set. `keys.json` is read at every run, so editing it needs no restart. It is listed in `.gitignore`.

A key is only sent to its provider's own host: `api.anthropic.com`, `api.openai.com`, or `127.0.0.1` for openai_compatible. Without this, a shared workflow could set `base_url` to someone else's server and collect your key when you queue it. To use another host, such as a proxy, OpenRouter, or a server elsewhere on your network, list it outside the workflow:

| Provider | Environment variable | `keys.json` |
| --- | --- | --- |
| anthropic | `ANTHROPIC_KEY_HOSTS` | `"key_hosts": {"anthropic": [...]}` |
| openai | `OPENAI_KEY_HOSTS` | `"key_hosts": {"openai": [...]}` |
| openai_compatible | `OPENAI_COMPATIBLE_KEY_HOSTS` | `"key_hosts": {"openai_compatible": [...]}` |

Hosts are plain names (`openrouter.ai`), comma or space separated in the variable. Listed hosts get the key over `https` only, except `localhost` and `127.0.0.1`. For anthropic and openai, an unlisted `base_url` is refused with an error. For openai_compatible, the request still goes out but without the key, so local servers that need none keep working. Redirects are never followed, so a listed host cannot pass the key on.

## Model Preview Popup

Hover a model in the Model Library sidebar to see a large popup with the preview images saved beside the model file, its base model, its name, and the trigger phrase, author, and description from its metadata when present.

### Model names

ComfyUI labels a model with the title its trainer wrote into the file, which is often `ComfyUI1`, `last`, or `tst_01`. For files moFlo knows (liked models, and others it found on Civitai by checksum), the sidebar and the popup show the model's name on Civitai instead, without the base model list authors put at its end: `1950's (Technicolor) style XL + F1D + Illu + Pony + zit + zib` shows as `1950's (Technicolor) style`, `Crystals [FLUX+SDXL+PONY+1.5]` as `Crystals`. A lone base word that may be part of the name (`Juggernaut XL`) stays. The popup adds the version and the trainer's title in small print. For other files with a title that says nothing, the file name is shown. Nothing in the file changes.

### Previews

Preview files are matched by name, next to the model:

| File | Role |
| --- | --- |
| `<name>.preview.<ext>` | Main preview (what ComfyUI shows as the icon) |
| `<name>.<ext>` | Also accepted as the main preview |
| `<name>.preview-2.<ext>`, `-3`, ... | Extras, shown as thumbnails |

Accepted extensions are `png`, `jpg`, `jpeg`, `webp`, and `gif`. Extras appear as a strip of thumbnails above the main picture; hover or click one to view it large. The popup stays put while you move into it, so the strip stays under the pointer.

Pictures load one at a time, main preview first, and moving to another model cancels whatever was still loading. Pictures for the last 8 models hovered are kept, so going back is instant.

Two things to know:

- When a model has preview files beside it, the thumbnail some authors embed inside the model file is ignored, so the sidebar icon stays on your preview.
- A model with no preview files shows its embedded thumbnail in the popup when it has one.

New preview files are picked up within about 30 seconds, without a restart.

### Generation settings

When the settings a picture was made with are known, a column beside it shows them: prompt, negative prompt, model, sampler, scheduler, steps, CFG, seed, size, and LoRAs with their weights. It follows the picture you are looking at. **Copy** copies the prompt or negative prompt; **Copy all** copies everything as one A1111-style block. Models with no settings for any of their pictures keep the narrow popup.

The settings come from, first match wins:

| Source | Where it comes from |
| --- | --- |
| `<name>.preview.json`, `<name>.preview-N.json` | Saved by moFlo beside each preview it downloads: what Civitai records for that image. For previews downloaded before, run `moflo -previews-only -preview-info` once. |
| Metadata inside the picture | A1111 / Forge `parameters` (PNG text, or JPEG/WebP EXIF), or the ComfyUI prompt graph in a PNG or WebP saved by ComfyUI. Your own renders dropped beside a model show their settings this way. |

A plain `<name>.<ext>` preview only uses metadata inside the picture, since `<name>.json` beside a model is the model's own info file. Civitai's resized images do not keep embedded metadata, which is why moFlo saves the settings separately.

### Base models

The top of the popup names the model's base model (for example **Flux.1 D**). It is worked out in this order:

1. The moFlo state file (`<models>/.moflo.json`), for files moFlo downloaded or identified.
2. A tag in the file or folder name, in any of the forms moFlo writes: `flux1_dev_x`, `x_flux1_dev`, `x.flux1_dev`, or a `flux1_dev/` folder.
3. The base model the file itself records (`ss_base_model_version` or `modelspec.architecture`).
4. A guess from the tensor names in the file header. The label's tooltip says when it was guessed.

Anything left over is **Unknown**.

The **Base models** button in the popup opens a list of every base model found, with a file count for each. Untick a base model to hide its files from the Model Library and from loader dropdowns in the graph. A model already chosen in a node stays visible there. The filter applies to `checkpoints`, `loras`, `diffusion_models`, `unet`, `embeddings`, `controlnet`, and `hypernetworks`; text encoders, VAEs, and upscalers are always shown. The choice is saved in your ComfyUI user settings, so it follows you across browsers.

## Sweeps

Three controller nodes that change settings on other nodes right before each queued run, so one **Run × N** tries N different setups:

| Node | Sets | On |
| --- | --- | --- |
| **Checkpoint Sweep** (loaders) | `ckpt_name`, `unet_name` | Load Checkpoint, Load Diffusion Model, Unet Loader (GGUF) |
| **Sampler Sweep** (sampling) | `sampler_name`, `scheduler`, `steps`, `cfg` | KSampler |
| **LoRA Strength Sweep** (loaders) | `strength_model`, `strength_clip` | LoRA loaders |

Each setting has a mode: **off** (leave it alone), **sweep** (step through the list, one value per run) or **random** (pick one each run). The values are written into the target node's own widgets, so the workflow saved in each image shows what was really used, and a filename prefix like `%CheckpointLoaderSimple.ckpt_name%_%KSampler.steps%` labels the images.

- **One counter for all of them.** Every sweep node in a workflow shares one counter and together they cover every combination. The status line shows the total ("12 combinations, set Run count to 12") and what the next run will use. **restart sweep** starts over from the first combination.
- **Images recreate themselves.** The workflow saved in an image holds the values its run used, with the sweep nodes switched off, so dropping the image into ComfyUI and pressing Run makes the same image. Images saved before this get their sweeps switched off when you load them. Tick **enabled** to sweep again. Workflow `.json` files keep their sweeps on. A seed set to *randomize* keeps the image's seed for the first Run and changes after that.
- **The model changes slowest.** Checkpoint Sweep always comes first, so each model is loaded once and everything else is swept with it, rather than reloading a model every run. Among the other sweep nodes, the one highest on the canvas changes slowest.
- **Which nodes it drives.** With nothing wired in, a sweep node drives every matching node in the workflow. To drive just one (say, the base checkpoint and not a refiner), wire that node's outputs through the sweep node: Checkpoint Sweep passes MODEL / CLIP / VAE through, Sampler Sweep passes LATENT through.
- **Lists.** Names: a comma list, or patterns such as `sdxl1/*`, `*juggernaut*`, `dpmpp_*`. `*` or empty means every one the loader lists. Numbers: `20,30,40` or ranges `20-40:5` (from-to:step).

### Checkpoint Sweep

`checkpoint_mode` / `checkpoints` drive `ckpt_name` on checkpoint loaders; `diffusion_mode` / `diffusion_models` drive `unet_name` on Load Diffusion Model and Unet Loader (GGUF). Both are on (sweep) by default, and either one is skipped when the workflow has no loader of that sort, so a GGUF-only or checkpoint-only workflow works as is. With both a Load Diffusion Model and a GGUF loader, the list holds both loaders' files, and each loader is only ever given a file from its own list.

`clip_mode` / `clips` drive `clip_name` on Load CLIP and CLIPLoader (GGUF), with the same check-box list (off by default). Clips change fastest of everything swept, then LoRA Sweep's strengths, then the model: every clip for each LoRA setting, for each model. With nothing wired into Checkpoint Sweep it drives every CLIP loader; with loaders wired in, wire the CLIP loader into `clip` as well (and take the `clip` output on). Dual and triple CLIP loaders (`clip_name1`, `clip_name2`) are not swept.

To sweep regular diffusion models and GGUF files in one pass, wire Load Diffusion Model's MODEL into `model` and Unet Loader (GGUF)'s MODEL into `model_2`, then connect Checkpoint Sweep's `model` output to the sampler. Each run, the `model` output carries the model from whichever loader got that run's file, and only that loader runs: both inputs are lazy, so the other model is never loaded. The status line says which input was used, e.g. *(via model_2)*.

Below each mode is a list of every model the loader lists, each with a check box, with an **only checked** box above it:

- **only checked** not ticked: every model in the list is used (the check marks are ignored; the list is dimmed).
- **only checked** ticked: only the checked models are used. With none checked, the status says *nothing checked* and nothing runs.

Each list shows 8 rows and scrolls with the mouse wheel. The count on the right shows how many are checked. Workflows saved with the old text boxes (`sdxl1/*`, `*juggernaut*`) load with those models checked and **only checked** ticked; `*` loads as every model.

`random_loras` decides what a LoRA Sweep in the same workflow does while the checkpoints change:

- **off**: the LoRA Sweep is left alone. It sets no strengths and picks nothing, so the LoRA loaders keep whatever values they have, and its rows no longer add to the combination count. Its status reads *left alone (Checkpoint Sweep random_loras is off)*.
- **new each run** (default): every run picks new random LoRAs and strengths, so each checkpoint gets a different set.
- **same for every checkpoint**: at the first run of a pass, LoRA Sweep picks its full set once: every LoRA set to **on**, plus random ones up to `max_loras`, with their random strengths. Every checkpoint in the pass then uses that same set, so the checkpoints are compared on the same LoRAs. LoRAs set to **sweep** still step through their strengths for each checkpoint. When the sweep starts over (after the last combination, **restart sweep**, or any changed setting), it picks a new set.

Workflows saved with the old `randomize_loras` switch turned off load with `random_loras` set to **off**.

The status line of each node shows which mode is on. LoRA Sweep shows the held set as *(held for every checkpoint)*, and Checkpoint Sweep says *(no LoRA Sweep)* if there is none.

The lists respect Model Preview Popup's base filter: base models you have hidden there are not listed or swept.

Every new model is a full load, which takes a while on small machines such as a Jetson, and **random** may load a different model every run. Prefer **sweep** for checkpoints, and keep the list short, for example a few patterns rather than `*` across a large folder.

## Image Recall

Drop an image anywhere in the ComfyUI window and get back what made it. The subgraph needs `Tagged.Image.Saver` and `Lora.Tag.Picker` installed too. The **Image Recall - Outpaint & Upscale** subgraph reads the checkpoint, LoRAs, prompts, seed, steps, cfg and sampler from the image. It lists them all on the node, where you can change any of them, then outpaints the image, upscales it, or both.

### Usage

1. Add the subgraph with one of these:
   - Node Library → **Image Recall** → **Image Recall - Outpaint & Upscale**.
   - Workflow menu → **Browse Templates** → **Image.Recall** → **Image Recall - Outpaint & Upscale**.
2. Drop an image anywhere in the window, or paste one with Ctrl+V. To get ComfyUI's normal behaviour (load the image's workflow), hold **Shift** while dropping. A drop onto some other node (a Load Image, say) is left to that node.
3. The panel on the node fills in what the image recorded. Lines in red are things it could not find, such as a missing LoRA, which is left unticked. Change anything there:
   - mode
   - checkpoint
   - each LoRA: on/off, model and clip strength, remove, add
   - **LoRA tags**: each ticked LoRA's tags as chips. Click a chip to add that tag to the prompt; the first 3 triggers start on. Choose whether tags go before or after the prompt. This is LoRA Tag Picker, running inside the subgraph.
   - prompt, negative, subject and its weight
   - seed, steps, cfg, sampler, scheduler. Next to the seed: 🎲 picks a new random seed now, and **after each run** chooses what happens to it once a run is queued: `fixed` (default), `increment`, `decrement` or `randomize`, the same as ComfyUI's control after generate.
   - aspect, where the original sits, feather
   - **Resize to** width × height: shrinks the original before outpainting, so more of the canvas is new (for example 640 × 640 on a 1344x768 canvas). `0` = fit the canvas; with one box at `0`, that side follows the image's ratio. The panel shows the resulting size.
   - **Blend** slider (Step 1): from *keep picture* to *scene eats it*. The left part (up to 70) widens the feather from 8 px to half the picture, so the new scene blends further into it. Past 70 the picture itself is redrawn too, up to 85% at the far right (like img2img at 0.85). The line under it shows the resulting feather and how much of the picture is redrawn.
   - upscale **Shape**: *auto* (in upscale mode the picture's own shape, otherwise the outpaint aspect), the picture's own shape, or a fixed ratio such as 16:9, with **stretch** or **crop** to fit. Plus long side, steps, denoise

   **Reset to image** reloads the image's own values.

   The **Checkpoint** and **Add LoRA** boxes open ComfyUI's list menu: type to filter by name or path, then click or press Enter. Tab to a box and press Enter to open it from the keyboard.

   **Lock settings** (the checkbox on the Mode row) keeps every setting as it is when you import another image: only the picture changes. It is saved with the workflow. **Reset to image** still works while it's on.

   **History** lists every image you've imported as thumbnails, each with the settings it was last used with. Click a thumbnail to load it with those settings (with Lock on, only the picture changes). Hover a thumbnail and click its **✕** to remove it from the history; the file stays in `ComfyUI/input`. Ctrl+mouse wheel over the thumbnails resizes them. The history is saved in `ComfyUI/user/default/image_recall_history.json`. Different images dropped with the same file name are now saved side by side (`image (1).png`) instead of replacing each other.
4. Queue.

| Mode | What runs | Cost (normal render = one 1024x1024 at the image's steps) |
| --- | --- | --- |
| `outpaint` | Step 1: grow the picture to the chosen aspect at SDXL size (1344x768 for 16:9) | about 1 |
| `outpaint + upscale` | Step 1, then Step 2 | about 3 |
| `upscale` | Step 2 only, on the original: lanczos resize to the render size (1920x1088), one SDXL pass at denoise 0.3, tiled decode, crop to the exact size (1920x1080) | about 2 |
| `fill black` | Step 1 on the picture itself: its black areas (bars, empty corners, gaps) are redrawn with the picture's own settings, at about 1 megapixel in the picture's own shape (1368x768 for 16:9) | about 1 |
| `fill black + upscale` | that, then Step 2 over the whole picture, which also evens out grain and light at the seams | about 3 |

**Fill black** settings (Step 1 in those modes):
- **Black up to**: how dark counts as black, 0–0.5 on the brightest channel (default 0.06). Raise it to 0.1–0.15 for JPEGs, whose black is noisy. Too high also takes dark shadows. Specks and lines under about 8 px are never filled.
- **Reach**: how many pixels the fill redraws into the picture around the black (default 24), so the seam is redrawn too.
- **Blend**: how far past that the fill eases out (up to 128 px). Past 70 it also lightly redraws the rest of the picture.

The parts the mode doesn't use don't run at all: the subgraph picks its path with lazy If/Else switches.

The panel's **Estimate** shows these numbers for your settings before you queue. After a run on this machine it adds minutes, timed from the progress bar. Every step runs whatever the denoise. Samplers such as `dpmpp_2s_ancestral`, `dpmpp_sde` and `heun` make 2 model calls per step, and the panel warns about them. On an 8 GB machine, many LoRAs also slow every step down.

### Mixing two pictures

Take one image's recipe (checkpoint, LoRAs, prompt, seed, sampler) and apply it to another picture's pixels. **Lock settings** does the work: drop the image whose look you want, tick Lock, then drop the picture to use. With Lock on, the panel ignores the dropped picture's own metadata; downloaded images often have none.

**A. Restyle a picture with another image's recipe**
1. **Mode**: `upscale`. Set it before dropping, because the prompt is filled in for the mode that's set at the time.
2. Drop the image whose look you want.
3. Tick **Lock settings**.
4. Drop the picture to restyle.
5. Step 2 **Shape**:
   - `16:9` with **stretch** gives a full 1920x1080.
   - *auto* keeps the picture's own shape.
6. Queue. About 2 normal renders.

**B. Put a picture in the middle of a new scene made with another image's recipe**
1. **Mode**: `outpaint + upscale`.
2. Drop the image whose look you want.
3. **Subject**: `none`. This keeps its prompt exactly, instead of weighting its subject down.
4. Step 1:
   - **Aspect** `16:9`, **Original at** `center`.
   - **Resize to**, e.g. `768 × 386`: the smaller the picture, the more of the canvas is new scene.
5. Tick **Lock settings**.
6. Drop the picture to place.
7. **Blend**:
   - About 45 gives a soft edge (feather about 128 px).
   - Slide left to keep more of the picture.
   - Slide right to let the scene take it over. Past 70 the picture itself is redrawn too.
8. Queue. About 3 normal renders.

### Image Recall (loaders)

| Input | Default | Notes |
| --- | --- | --- |
| `image` | | An image in ComfyUI's input folder. Drop or upload it onto the node. |
| `checkpoint` | `(from image)` | Uses the checkpoint the image names; pick one to override it. |
| `apply_loras` | on | Loads the LoRAs the image names, in order. |
| `lora_scale` | `1.0` | Multiplies every recalled LoRA strength. |
| `prompt_prefix` | `wide shot` | Put in front of the recalled prompt. Not added again if the prompt already starts with it. |
| `prompt_override`, `negative_override` | | Replace the recalled prompt or negative when not empty. |
| `subject` | | Main object of the picture (`cat`, or `cat, kitten`). Weighted down in the `outpaint_positive` output so the outpainted area doesn't repeat it. Empty = first part of the prompt (quality tags skipped); `none` = off. |
| `subject_weight` | `0.4` | Subject weight in `outpaint_positive`: `0` removes it, `1` leaves the prompt as is. |
| `mode` | `outpaint + upscale` | `outpaint`, `outpaint + upscale`, `upscale`, `fill black` or `fill black + upscale`. Sets the `do_outpaint` / `do_upscale` outputs, which pick the path in the subgraph. |
| `settings` | | The panel's edits, as JSON. They override what the image recorded. Empty = use the image. |

Outputs: `model`, `clip`, `vae` (LoRAs applied), `image`, `positive`, `negative`, `seed`, `steps`, `cfg`, `sampler_name`, `scheduler` (these wire straight into KSampler), `info`, `outpaint_positive`, `do_outpaint` and `do_upscale`.

It reads, in this order, filling in whatever is still missing: Tagged Image Saver's fields (`Checkpoint`, `Prompt`, `Lora`, ...), the ComfyUI graph (the first sampler feeding the save node, its LoRAs and prompt text), and A1111 `parameters` text with `<lora:name:weight>` tags (Civitai, Forge, moFlo previews). Model names are matched by path first, then by file name, preferring the checkpoint's own folder (so a LoRA `foo` resolves to `sdxl1/foo.safetensors` next to an `sdxl1/` checkpoint).

When queued, it writes the resolved checkpoint, LoRAs and settings into its own entry of the saved graph. Tagged Image Saver then names and tags the result correctly, and a later Image Recall of the result works too.

### Outpaint Canvas (image)

| Input | Default | Notes |
| --- | --- | --- |
| `aspect` | `16:9` | `16:9 9:16 21:9 9:21 4:3 3:4 3:2 2:3 1:1`. The canvas is SDXL's bucket for it: 1344x768, 1536x640, 1152x896, 1216x832, 1024x1024 (and portrait). |
| `anchor` | `center` | Where the original sits: `center` grows both sides, `left` grows to the right, `top` grows downward, and so on. |
| `feather` | `48` | Pixels of the original blended into the new area (0–1024). |
| `upscale_by` | `2.0` | Sets `final_width` / `final_height`: the canvas times this, trimmed to the exact ratio. |
| `resize_width`, `resize_height` | `0` | Resize the original to this size before placing it. `0` = fit the canvas; with only one set, the other follows the image's ratio. Never larger than the canvas. |
| `repaint_original` | `0.0` | How much of the original itself is redrawn: `0` = kept, `0.5` = like img2img at 0.5, `1` = replaced by the new scene. |
| `fill_black` | `false` | Instead of outpainting: the canvas is the picture itself (about 1 megapixel, its own shape) and the mask is its black areas. `aspect`, `anchor` and resize are ignored. The panel turns it on for the `fill black` modes. |
| `black_tolerance` | `0.06` | How dark counts as black (brightest channel at or below this). |
| `fill_reach` | `24` | Pixels the mask reaches into the picture around the black areas (0–256). `feather` then eases it out further (up to 256). |

Outputs `canvas` (the original scaled onto a gray canvas), `mask` (1 = generate), `width`, `height`, `final_width`, `final_height`.

### Upscale Size (image)

| Input | Default | Notes |
| --- | --- | --- |
| `aspect` | `(from image)` | The result's ratio: the image's own, or one of the Outpaint Canvas ratios. |
| `long_side` | `1920` | Long side of the result. |

Outputs: `render_width` and `render_height` (rounded up to 64; 1920x1088 for 16:9) for the upscale pass, and `width` and `height` (the exact ratio, 1920x1080) to crop to afterwards.

## Krea2 Depth

One node, **Krea2 Depth Apply**, that runs the [Krea-2 depth ControlNet-LoRA](https://huggingface.co/Patil/Krea-2-depth-controlnet) on ComfyUI's built-in Krea-2 support. Give it a depth map and a prompt: the image follows the depth map's 3D layout, with whatever content and style the prompt asks for. It works on Krea-2 Raw and Turbo (the LoRA was trained on Raw).

The LoRA can't go through a normal LoRA loader. Its key names aren't ones ComfyUI recognizes, so a LoRA loader applies nothing, and it needs the depth latent fed into the model next to the image latent at every step, which ComfyUI's Krea-2 doesn't do on its own. The node takes care of both on a copy of the model; the model you pass in is left unchanged.

### Setup

1. Download `depth-control-lora.safetensors` (862 MB) into your LoRA folder, for example `models/loras/krea2/`:
   ```sh
   hf download Patil/Krea-2-depth-controlnet depth-control-lora.safetensors --local-dir ~/ComfyUI/models/loras/krea2
   ```
2. For the depth map, [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux)'s **Depth Anything V2 - Relative** is what the LoRA was trained with. Any depth map with near = white works.

### Use

```
Load Image -> (resize to the generation size) -> Depth Anything V2 -+
UNETLoader (Krea-2) ------------------------------------------------+-> Krea2 Depth Apply -> KSampler
VAELoader (qwen_image_vae) -----------------------------------------+
```

| input | notes |
| --- | --- |
| `model` | A Krea-2 model (Raw or Turbo, any fp8/int8/bf16 file). Other models are refused. |
| `vae` | The Krea-2 VAE (`qwen_image_vae`), used to encode the depth map. |
| `depth_image` | The depth map, the same size as the latent you generate. A different size is resized to fit (center crop), with a warning in the console. |
| `lora_name` | The depth LoRA. Files with "depth" in the name are listed first. |
| `strength` | 1.0 by default. Lower follows the depth map more loosely, higher more tightly at some cost in quality. |
| `mask` | Optional. Limits the depth map to the white area; elsewhere the model gets no depth information and draws freely. Soft edges blend. |

Sample as usual: Turbo at 8 steps, cfg 1, euler/simple; Raw at 28+ steps with real CFG. `Krea2.Depth/example_workflow_api.json` is a complete Turbo workflow (API format: queue it through the API, or drag it onto the canvas).

With a mask, the area outside it comes out as a normal image, not a flat wall. The LoRA still changes the overall look a little (in tests, darker and more contrasty than the plain model), since its weights apply to the whole image. To keep part of an existing image exactly as it is, use ordinary inpainting instead (VAE Encode the image, Set Latent Noise Mask) together with this node.

Best inputs are photos and renders with real perspective. Flat illustrations give an almost uniform depth map, so the control has little to work with. Use one Krea2 Depth Apply per model; a second one on the same model is refused.

### Save Depth Map

Saves depth maps as `depth_00001.png`, `depth_00002.png`, ... in `output/depth/` (the `folder` input), and never saves the same map twice. It keeps its own list in `user/krea2_depth/depth_maps.json`, outside the output folder, so a tool that empties the output folder (zipping it up and deleting the files) leaves the list alone. The list has one section per save folder. Each entry holds the file name, a hash of the map's pixels, its size, and the image file it was made from, with that file's hash, found by following the links upstream to the Load Image node.

- A map is **not saved** if its pixels match a map on the list, or if it comes from the same source image (same content, same size). The console says `already saved as depth_00012.png`, and the node shows the earlier file, or a temporary preview if that file has since been moved or deleted.
- **save_all** (off by default) saves it regardless, under the next number, every time you queue.
- The number keeps counting across restarts and emptied folders. The next one is one past the highest of the list's counter and the `depth_N` files in the folder.
- Older versions kept the list in the save folder. The first save moves it to the new place and removes it from the output folder.

Outputs: the images (passed through) and the file name, so it can sit in the middle of a chain.

## GGUF Stream

One node, **Unet Loader (GGUF, streaming)**, a drop-in for ComfyUI-GGUF's **Unet Loader (GGUF)** that loads the model so ComfyUI streams it from disk a layer at a time, as it does for safetensors models.

ComfyUI's dynamic VRAM loading keeps a safetensors model's weights in the file and copies each layer to the GPU only while it runs, so a 12 GB model runs on an 8 GB machine. ComfyUI-GGUF's loader doesn't take part in that: it loads the whole GGUF, so a GGUF bigger than free memory stalls the machine in swap. This node maps the GGUF the way ComfyUI maps a safetensors file and keeps the quantized blocks as they are in the file. Each layer is dequantized on the GPU right before it runs.

- **Use:** pick the file in `unet_name` (the same `.gguf` list as Unet Loader (GGUF)) and wire `MODEL` on as usual. Checkpoint Sweep sweeps it like any other diffusion model loader: wire it into the sweep's `model_2`, next to Load Diffusion Model in `model`.
- **Formats:** every quant ComfyUI-GGUF can dequantize (Q4_0, Q8_0, Q4_K, Q6_K, ...), plus F32, F16 and BF16 tensors.
- **LoRAs:** work on Q4_0 and Q8_0 files. When ComfyUI keeps a LoRA-patched layer on the GPU, it rounds the patched weights back to the file's format. Rounding is stochastic, so the LoRA's effect is kept on average rather than lost to 4-bit rounding. Other quants refuse a LoRA with a message (use Unet Loader (GGUF) for those).
- **Needs:** ComfyUI-GGUF installed (its dequantizers are used) and dynamic VRAM on, which is ComfyUI's default. With `--disable-dynamic-vram`, the model is loaded whole, as with ComfyUI-GGUF's loader.

## Queue Editor

Shows what is in the queue and lets you change the jobs that are still waiting. ComfyUI itself can only delete a queued job.

**Open it** either way; both show the same list:

- **Sidebar:** click the **Queue Editor** icon (sliders) in the left sidebar.
- **Node:** double-click an empty part of the canvas, type `Queue Editor`, and press Enter (or right-click the canvas → **Add Node** → **utils** → **Queue Editor**). The node is only a panel: it is never sent with a run, and it does nothing to the workflow it sits in.

**Each row** is one job: `▶` for the one running (with a progress bar), then `#1`, `#2`... in the order they will run. The row shows the time it was queued, the checkpoint, LoRAs, seed, steps, cfg, sampler/scheduler and size, and under that the start of the positive prompt. Hover the summary for the full LoRA list.

To **reorder**, drag a waiting job by its grip `⠿` (left end of the row) and drop it where it should run. A green line shows where it will land. Drag near the top or bottom edge of the list to scroll it.

| Button | What it does |
| --- | --- |
| `⤒` | Move the job to the front, so it runs next |
| `⧉` | Add a copy right after it (a copy of the running job goes to the front) |
| `⧉🎲` | The same, with a new random seed in every `seed` / `noise_seed` |
| `✕` | Delete the job |
| `Edit` | Open its settings (below) |
| `Cancel` | On the running job: stop it |

**Edit** lists the job's settings grouped by node, under each node's title:

- **Key fields** shows seeds, steps, cfg, sampler, scheduler, denoise, prompt texts, checkpoint, diffusion model, CLIP (text encoder) and VAE file names, LoRA names and strengths, size, batch size, and the file name prefix. **All fields** shows every setting. The filter box narrows either list by node or field name.
- Dropdowns list what is installed, and open ComfyUI's own list menu: start typing to filter it, as in a LoRA loader. That includes the LoRA and position pickers under **Add**. A value that is not installed any more is marked `(not installed)`. `🎲` beside a seed picks a new one. Inputs that are wired to another node are not listed; only values typed into the job can change.
- **LoRAs**, at the top, lists every LoRA in the job with its strengths.
  - `✕` removes one. A LoRA loader node is taken out, and the model and clip are wired straight past it. For an rgthree Power Lora Loader, only that entry is taken out.
  - To **add** one: pick the LoRA, set its model and clip strengths, choose where it goes, and click **Add**. It can go after the last LoRA loader of a chain, or right after a model loader. A new Load LoRA node is wired in there. If there is no CLIP at that point (for example after Load Diffusion Model), it uses the one CLIP source the text encoders read. If there isn't exactly one, it adds a model-only LoRA, and the clip box is greyed out.
  - Adding or removing a LoRA takes effect at once, and also saves any field changes you haven't saved yet.
  - The saved image's workflow gets the same change. An added LoRA shows as a new node under the one it follows. A removed loader shows as bypassed; a removed rgthree entry shows switched off. A LoRA inside a subgraph is changed in the run, but not in the saved workflow, and the note under the row says so.
- Changed fields turn orange. **Save** writes them into the waiting job, and **Revert** drops them. ComfyUI checks a saved job the same way it checks a new one. If it refuses a value (for example a number past the field's maximum), the job stays as it was and the reason shows in red under the field.
- A job that starts running before you save it can't be changed any more. Saving then says so, and changes nothing.
- The workflow embedded in the saved PNG is updated too, so dragging the image back in shows the values that were really used. If that fails for a field (an unusual custom node), the note under the row names it. The run still uses the new value; only the copy of the workflow inside the image keeps the old one.

**`→ all`** beside a field sets that value on every other waiting job. It asks first. In each job it changes the node with the same id and type. If there is none, it uses the only node of that type in the job. A job with none, or with more than one, is skipped. The message afterwards says how many jobs changed and why any were skipped (for example `Skipped: 1 no KSampler`). The job you are editing keeps the value as an unsaved change: press **Save** for it too.

The list follows the queue as it changes. It never redraws a job you are partway through editing. If someone else (another tab, a script) changes that job meanwhile, a note says so: **Save** applies your changes on top of the new version, and **Revert** shows the new version.

**Free memory on model change** (checkbox at the top of the panel, on by default). Before a job that loads a checkpoint, diffusion model or text encoder the previous job didn't load, ComfyUI unloads every model and clears its cache first, as ComfyUI's own `/free` does. Without it, the old model is still held while the new one loads, and on the Orin the job fails with `VRAM reservation failed`. Each switch costs a model reload; jobs that only change LoRAs or settings are not affected. The setting is kept in `~/ComfyUI/user/queue_editor.json`, applies to every job in the queue (however it was queued), and needs a ComfyUI restart the first time.

**History and Favorites** (tabs under the panel title). **History** keeps the last 20 different jobs that ran, newest first. A job is recorded when it starts running, so changes made in the Queue Editor are included. "Different" means any setting except the seed: a new prompt, strength or model is a new entry. A run that only has a new seed replaces its earlier entry, moves it back to the top and keeps the newest seed. Each entry has **Load** (opens the workflow in a new canvas tab), **Queue** (runs it again exactly as it was), **★** (copies it to Favorites) and **✕** (removes it). **Favorites** keeps everything you star, with no limit, and adds **Rename**. Both are kept in `~/ComfyUI/user/queue_editor_history.json` and `~/ComfyUI/user/queue_editor_favorites.json`. Only the job and its workflow are saved, never client ids or API keys. Needs a ComfyUI restart the first time.

**Order in the image feed.** ComfyUI sorts finished jobs (the assets panel and the image feed) by the time each job was queued. A job you move up the queue would land among older images. So when a job starts before one queued after it, the Queue Editor moves its time to just after the last job that started, and its images go to the top as usual. Jobs that run in normal order keep their real times.

## moFlo

A command-line tool that downloads the models you have liked on Civitai into your ComfyUI models folder, without ever fetching one you already have. It also saves preview images in the layout Model Preview Popup reads, can tag file names with their base model, and can identify model files you got elsewhere.

Every version you liked (thumbs-up) is downloaded, each one as its own file. When Civitai shows no like on any single version of a liked model, only its newest version per base model is downloaded. "Newest" goes by version id, not by the order the creator lists versions in.

moFlo was called civitai-likes. Its first run carries everything over: the config (`~/.config/civitai-likes/config.json`, or the older `config` file beside it) is imported into `~/.config/moflo/config.json`, and the state file `<models>/.civitai-likes.json` is moved to `<models>/.moflo.json`. Model Preview Popup reads either state file, so nothing breaks in between. The API token stays where it was (`CIVITAI_TOKEN` or `~/.config/civitai/token`).

### Setup

Build it (Go 1.21+, standard library only):

```sh
cd "moFlo"
go build -o moflo moflo.go
```

A prebuilt `moflo.linux.arm64` binary is included for 64-bit ARM Linux. To build for another platform, set `GOOS` and `GOARCH`, for example `GOOS=windows GOARCH=amd64 go build -o moflo.exe moflo.go`.

Create an API key at <https://civitai.com/user/account>, then either export it or save it to a file:

```sh
export CIVITAI_TOKEN=...
# or
mkdir -p ~/.config/civitai && echo '...' > ~/.config/civitai/token
```

The environment variable wins when both are set.

### Usage

```sh
moflo -n                 # show what would happen, change nothing
moflo                    # first run: pick base models; then show the plan, ask, download
moflo -yes               # no question asked
moflo -reconfig          # pick again which base models are downloaded
moflo -base pony         # only Pony models, this run
moflo -base sdxl1,sd1    # only these base models, this run
moflo -download-to /mnt/usb/models -base pony   # put what is missing in that folder, this run
moflo -set-conf -previews 3 -tag folder   # save these as the defaults in the config file
moflo -previews 4        # keep up to 4 preview images per model
moflo -previews-only     # only fetch missing previews for models you have
moflo -previews-only -preview-info   # also save generation settings for previews you already have
moflo -rename            # also rename files you already have to the tagged form
moflo -rename-only       # only rename, no downloads or previews
moflo -rename-only -local          # also rename files that are not liked models, looked up by checksum
moflo -rename-only -local -guess   # and tag the ones Civitai does not know from their metadata
moflo -tag folder -rename-only     # switch to loras/flux1_dev/x.safetensors style
moflo -restore-names -n  # list model files moFlo renamed, with the name each had before
moflo -restore-names     # give them that name back (previews and info files too)
moflo -checksum          # checksum every model file now (slow, once)
moflo -ea                # only retry early access versions refused before
moflo -ea -all           # retry those, and do everything a normal run does
```

Start with `-n` to see the plan before anything is written. Ctrl+C stops cleanly at any point; checksums done so far are kept. Only one run works on a models folder at a time: a second one stops and names the run that is going (a `-n` run goes ahead with a warning).

| Flag | Default | Meaning |
| --- | --- | --- |
| `-models` | `~/ComfyUI/models` | ComfyUI models folder |
| `-base` | from the config | Base models to handle this run (downloads, renames, previews), comma separated, as tags (`flux1_dev`) or Civitai names (`"Flux.1 D"`); `all` handles every base. Without it, the config's choice applies. |
| `-download-to` | | Put downloads in this folder instead, this run only; see [Downloading somewhere else](#downloading-somewhere-else) |
| `-tag` | `front` | Where the base model tag goes in file names; see [File names](#file-names). |
| `-name` | `civitai` | What downloaded files are called: `civitai`, `auto` or `model`; see [File names](#file-names). |
| `-prefer` | | Kinds of file to download when a version has several, best first; see [Preferred file types](#preferred-file-types) |
| `-previews` | `1` | Preview images to keep per model file (`0` for none) |
| `-previews-only` | off | Only fetch missing previews for liked models already on disk |
| `-preview-info` | off | Also save generation settings for preview pictures already on disk that have none; see [Previews](#what-it-does) |
| `-rename` | off | Also rename files you already have to the tagged form. This run only: never saved by `-set-conf`, and dropped from the config file if it is there |
| `-rename-only` | off | Only rename; no downloads, no previews. This run only, like `-rename` |
| `-restore-names` | off | Give model files moFlo renamed the name they had before, in the folder they are in now; see [Getting old names back](#getting-old-names-back) |
| `-local` | off | Also look up model files that are not liked models on Civitai by checksum, so they get tagged and previewed too. With `-base`, only files whose name, folder or record says they are for those bases |
| `-guess` | off | Tag model files Civitai does not know from the base model their own metadata names |
| `-checksum` | off | Checksum every model file with none on record (files that could be a liked file, or a copy of another, are checksummed anyway). With `-base`, only files that matter to those base models, in both cases |
| `-ea` | off | Retry early access versions refused before; with `-all`, also do a normal run |
| `-yes` | off | Go ahead without asking |
| `-n` | off | Show the plan; change nothing |
| `-max` | `1000` | Refuse to act on a likes list longer than this |
| `-state` | `<models>/.moflo.json` | State file |
| `-token-file` | `~/.config/civitai/token` | File holding the API token |
| `-api` | `https://civitai.com` | Civitai base URL |
| `-config` | `~/.config/moflo/config.json` | The [config file](#config-file) |
| `-set-conf` | | Save the flags given on the command line into the config file as the new defaults (`-base` sets which base models are downloaded). `-n` is never saved. |
| `-reconfig` | | List the base models in your likes again and ask which to download |
| `-print-config` | | Print the config as it applies to this run, and exit |
| `-version` | | Print the version and exit |

`-rename-only` cannot be combined with `-previews-only` or `-ea`, and `-previews-only` cannot be combined with `-ea`.

Every run lists the other base models found in your likes that are not downloaded, and says per base model how many files are on disk and how many are to download.

### Preferred file types

Many models come in several forms of one version (`fp8`, `bf16`, GGUF...). `-prefer fp8,bf16` downloads the fp8 file, or the bf16 one if there is no fp8. Save it with `moflo -set-conf -prefer fp8,bf16`, or set `"prefer"` under `settings` in the [config file](#config-file), or under one base model for that base only.

- `fp8`, `fp16`, `bf16`, `fp32`, `int8` and `nf4` go by the precision Civitai gives the file; `gguf` takes any GGUF. Any other word is looked for in the file name: `q8_0`, `convrot`, `aio`.
- Of several files of one type, Civitai's main file is taken, else the smallest.
- When a version has none of them, or nothing is set, Civitai's main file is downloaded.
- It only chooses downloads. A version you already have in any form is not downloaded again in another.

### Downloading somewhere else

`moflo -download-to <folder>` puts this run's downloads and their previews straight into `<folder>`, with no subfolders, and does not check disk space. The folder must exist. Only what is neither in the models folder nor anywhere under `<folder>` is downloaded, and the other flags (`-base`, `-name`, `-previews`, `-ea`...) apply as usual. If the disk fills up the run stops; the next one resumes the partial file.

Files you already have are not renamed, cleaned up or given previews. A newer version still follows the model's [`update`](#updates): with `replace`, the older version is removed from the models folder once the new file checks out. The folder is never saved as a default, and a later run without the flag does not look in it, so models left there are downloaded again. It cannot be combined with `-rename`, `-rename-only`, `-restore-names`, `-previews-only` or `-checksum-only`; `-local`, `-guess` and `-preview-info` are ignored.

### Config file

`~/.config/moflo/config.json` (on macOS, `~/Library/Application Support/moflo/config.json`) holds the default of every flag, which base models are downloaded, and per base model the liked models with what became of each. It is created on the first run.

**First run.** The base models in your likes are listed by number; answer with the ones to download, `1 2 3` or `1,2,3` (ranges like `2-5`, `all` and `none` work too; Enter means all). The answer is saved; change it in the file, or run `-reconfig` to be asked again. With `-yes` on the first run nothing can be asked, so every base model is set to download.

**New base models.** When a liked model brings a base model the file has no choice for, `newBaseModels` decides: `ask` (the default) lists them, marked new, with the others; `download` or `skip` decides without asking. A run with `-yes` cannot ask, so it leaves new ones off and says so.

**Flags.** A flag on the command line applies to that run only. Add `-set-conf` to save the flags given into the file as new defaults: `moflo -set-conf -previews 3 -tag folder`. Add `-n` to save without downloading anything.

The file looks like this (the `help` section, written by the tool, explains every setting):

```json
{
  "newBaseModels": "ask",
  "settings": {
    "models": "/home/jetson/ComfyUI/models",
    "tag": "front",
    "previews": 1,
    "prefer": "fp8,bf16",
    "yes": false
  },
  "bases": {
    "flux1_dev": {
      "name": "Flux.1 D",
      "download": true,
      "previews": 3,
      "prefer": "gguf",
      "models": {
        "10": { "name": "Amanita", "type": "LORA", "download": true, "update": "replace", "status": "on disk",
                "version": "v1-flux", "file": "loras/flux1_dev_Amanita.safetensors", "updated": "2026-10-16" },
        "40": { "name": "Early Bird", "type": "LORA", "download": true, "update": "keep",
                "status": "held back: refused Oct 16 (403 ...); early access ends Jan 1 2099" }
      }
    },
    "sdxl1": {
      "name": "SDXL 1.0",
      "download": true,
      "previews": null,
      "prefer": null,
      "models": {
        "10": { "name": "Amanita", "type": "LORA", "download": false, "update": "replace",
                "status": "skipped: not downloaded: \"download\" is false for it in the config" }
      }
    },
    "pony": { "name": "Pony", "download": false, "previews": null, "prefer": null, "models": {
        "10": { "name": "Amanita", "type": "LORA", "download": true, "update": "never", "status": "base model not downloaded" } } }
  }
}
```

| Part | Yours to set | Written by the tool |
| --- | --- | --- |
| `settings` | Every flag's default | Settings missing from the file, at their built-in default |
| `newBaseModels` | `ask`, `download` or `skip` | |
| `bases.<base>.download` | `true` / `false` (`null`: not chosen yet, asked about) | Your answer to the numbered list |
| `bases.<base>.previews` | A number for this base only; `null` uses the setting. A `-previews` flag on the command line wins. | |
| `bases.<base>.prefer` | [Preferred file types](#preferred-file-types) for this base only, as in `"fp8,bf16"`; `null` uses the setting. A `-prefer` flag on the command line wins. | |
| `bases.<base>.models.<id>.download` | `false` keeps this liked model from being downloaded for this base | `true` for a model met for the first time |
| `bases.<base>.models.<id>.update` | What a newer version than the one on disk does: `replace`, `keep` or `never` (see [Updates](#updates)) | `replace` for a model met for the first time |
| `bases.<base>.models.<id>` other fields | | Name, type, status, version, file, date of the last change (for the newest version); `versions`: name, status and file of each version handled, by version id |

Models are keyed by their Civitai model id, and listed under every base model they have a version for, including base models you do not download, so you can switch one off before turning its base on. To get one LoRA for one base model only, set `"download": false` on it under the others. Upscalers and other models with no base model are under `none`. A model you unlike is kept and marked `no longer liked`.

#### Updates

Every run checks the liked models of the base models it handles that run for a version newer than the one you have. Each model's `update` says what happens:

| `update` | A newer version is... |
| --- | --- |
| `replace` (default) | Downloaded. Once it checks out, the older version and its previews and info files are removed. When the new version has the same file name as the old one, it takes the old file's place in one step, so saved workflows keep working. |
| `keep` | Downloaded beside the older version, which stays. |
| `never` | Not downloaded; you stay with the version you have. |

An older version is only removed when its checksum shows it is that version: a file matched by name and size alone is kept, with a note (moFlo asks to checksum such files before planning, and `-checksum` does all of them). A file a symbolic link points to is never removed. When the newer version is not downloaded after all (`"download": false`, early access held back, `-previews-only`, `-rename-only`), the older one stays and is handled as a file you have. `-n` shows every replacement before it happens. The `-latest` flag and per-base `latest` of earlier versions are gone; they are dropped from the config file.

The tool only ever rewrites its own parts. If you edit the file while a run is going, your edits are kept; they take effect on the next run. A mistake in the file stops the run with its line and column. A config from civitai-likes (see above) is imported the first time and no longer read.

### File names

**The name.** `-name` picks it:

| `-name` | Result |
| --- | --- |
| `civitai` | Civitai's file name, always. The default. |
| `auto` | Civitai's file name, unless it says nothing or another liked model uses the same one. Then the model's name and version: `World of Filaments (V2 "Glass")` becomes `World_of_Filaments_V2_Glass.safetensors`. A name says nothing when it is a trainer's or ComfyUI's default (`ComfyUI1`, `ComfyUI 1`, `lora`, `last`, `pytorch_lora_weights`), a UUID, a number, a base model's name (`sdxl`), or when what is left once counters, versions and base model words are taken off is five letters or fewer (`tst_01`, `kids4`, `trip4`). |
| `model` | The model's name and version, always. |

Built names start from the model's name without the base model list at its end (see [Model names](#model-names)), then keep letters of any script, digits, `-` and `.`; spaces and other characters become single underscores, apostrophes, brackets, quotes and emoji are dropped, and names are cut at 120 characters. Files you already have are found under either name. With `-rename` they are renamed to the new one, previews included; the plan says why. Model files that are not liked models but that Civitai knows by their checksum (`-local`, or found by an earlier `-local` run) are named the same way; for those found before this version, the name is built from the model name alone. Saved ComfyUI workflows refer to LoRAs and checkpoints by file name, so `-name model -rename` on a big collection breaks those workflows; `auto` only touches names that were useless anyway.

Renaming files you already have never happens unless `-rename` or `-rename-only` is typed on that run: they cannot be made defaults, because ComfyUI workflows, saved images and other programs refer to model files by name. moFlo does not need a file's name to know it: every file is matched by name, then size and checksum, and `.moflo.json` keeps its Civitai model, version and file ids, so the config lists the models by their Civitai names and Model Preview Popup shows those names, whatever the files are called.

#### Getting old names back

Every rename is recorded in `.moflo.json` (`renamedFrom`), and `moflo -restore-names` puts the first name back, in the folder the file is in now, with its previews and info files; the config's `file` entries follow. For files renamed before moFlo recorded that, the old name is read from what other programs kept under it and that still matches the file exactly: rgthree's `.rgthree-info.json` (same checksum) and Model Preview Popup's cache (same modified time of the file or its preview pictures, which a rename keeps). Only files renamed after they were written are considered. `-n` lists what would change and which names saved workflows use; a file with two different old names on record is left alone.

**The base model tag.**

Files are saved with their base model tag in the name, so loader lists group by base model. `-tag` picks the form:

| `-tag` | Result |
| --- | --- |
| `front` | `loras/flux1_dev_some_lora.safetensors` |
| `end` | `loras/some_lora_flux1_dev.safetensors` |
| `dot` | `loras/some_lora.flux1_dev.safetensors` |
| `folder` | `loras/flux1_dev/some_lora.safetensors` |
| `none` | `loras/some_lora.safetensors` (Civitai's name, untouched) |

Files saved under any of these forms are recognised, so you can change `-tag` later and run `-rename-only` to move existing files to the new form. Previews, their settings files, and info files beside a model (`.preview.*`, `.preview-N.*`, `.civitai.info`, `.json`, `.txt`) move with it. A file in one tag folder is moved to its own, never nested (`loras/sdxl1/x` for a Pony file becomes `loras/pony/x`). A `.gguf` diffusion model filed under `checkpoints` is moved to `diffusion_models`, where ComfyUI's GGUF loader looks for it.

Tags are short forms of Civitai's base model names: `Flux.1 D` is `flux1_dev`, `Flux.1 S` is `flux1_schnell`, `SDXL 1.0` is `sdxl1`, `SD 1.5` is `sd1`, `Krea 2` is `krea2`, `Pony V7` is `pony_v7`, and so on. Upscalers work with any base model and are never tagged.

### What it does

- **Versions.** A liked model with versions for several base models gets one file per selected base model, the newest version for each. When a newer version comes out, the next run gets it and, by default, removes the older one; see [Updates](#updates).
- **Placement.** Civitai calls bare diffusion models checkpoints too, so moFlo reads the start of each such file before downloading it: with a text encoder inside it goes to `checkpoints`, without one (or as a GGUF) to `diffusion_models`. A file that cannot be read in advance is checked once it is downloaded; `.ckpt` and `.pt` files cannot be told apart and go to `checkpoints`. Files you already have are not moved, and a new version that takes an older one's place under the same name stays in its folder. Every other Civitai model type goes to its ComfyUI folder: `loras` (LORA, LoCon, DoRA), `embeddings`, `vae`, `controlnet`, `upscale_models`, `hypernetworks`, `animatediff_models`.
- **Duplicate checks.** Before downloading, each file is checked against the whole models tree, whatever folder it was filed under and whichever `-tag` form it has: first by name for every version, then by size and SHA-256 to catch a copy saved under another name. Only what is missing is downloaded, and nothing is ever overwritten, except an older version that a newer one with the same name replaces (see [Updates](#updates)). A file that could be a liked file under another name (the same size, or the same name for two liked files) needs a checksum to settle it. moFlo asks first: it lists each file it wants to checksum with the reason, the total size, and what happens without it, and checksums only on yes (`-yes` says yes; no answer counts as no). Each file is checksummed once and the result kept, so the question does not come back for it. Said no, such a file is left alone and so is the liked file it may be, so nothing is downloaded twice; the next run asks again. `-checksum` and `-local` are themselves the request, so they do not ask.
- **Copies and leftovers.** The same file stored twice in one models folder (as two runs with different `-tag` leave behind, `loras/sdxl1/x` and `loras/sdxl1_x`, say) is found by checksum (asked first, as above) and cut down to one: the copy named the way `-tag` names files now is kept (else the one with the most previews, else the oldest), and its twin's previews and settings files move over when it lacks them. A partial download (`.part`) whose finished file is already there is removed, and so is a failed download (`.unverified`) of a file now on disk and checksummed, under any `-tag` form. Both are listed in the plan with the space they free, and happen only when you say yes. A file a symbolic link points to is never removed or renamed, and copies in different folders (`loras` and `checkpoints`) are left alone.
- **Previews.** Each model file gets the first still image from its Civitai page saved beside it as `<name>.preview.<ext>`, safe-for-work images first. With `-previews N`, extras are saved as `<name>.preview-2.<ext>` and so on; rename the one you want to `<name>.preview.<ext>` to make it the icon (rename its `.json` with it, or the settings stay with the old name). Files you already have get previews too, unless one is already there. Beside each preview goes `<name>.preview.json` (`.preview-N.json` for extras) with what Civitai records about how that picture was made, which Model Preview Popup shows; when the model listing carries none, the version's image gallery is checked. Previews saved before this existed get theirs with `-preview-info`: which Civitai image a picture is cannot be told from its name, so up to 16 of the model's images are downloaded again and matched byte for byte. Pictures that match none (your own, say) are counted and left alone.
- **Other model files.** With `-local`, model files no liked model accounts for (in `checkpoints`, `loras`, `diffusion_models`, `unet`, `embeddings`, `controlnet`, `hypernetworks`, `vae`, `animatediff_models`) are checksummed once and looked up on Civitai, so they get tagged and previewed like the rest. With `-guess`, files Civitai does not know, such as your own trainings, are tagged from the base model their metadata names. Whatever is left without a base model is listed with the reason.
- **Checksums.** The state file records what has been seen. Downloads are always checksummed to verify them; a download that fails is kept aside as `<name>.unverified`, hidden from ComfyUI, and downloaded again on the next run; the bad copy goes once a good one checks out. Other files are checksummed when they might be a liked file or a copy (see above), with `-checksum`, or with `-local`, each once.
- **Early access.** A version Civitai refuses to hand over (401, 402, or 403, typically early access you have not paid for) is recorded in the state file rather than reported as a failure. Later runs hold it back until its early access ends, or indefinitely if Civitai gives no end date, and list it under "Refused before, held back". Run with `-ea` once you have paid for it to try again right away; on its own, `-ea` retries only those versions, and `-ea -all` also does a full run. moFlo does not ask about early access before downloading: it looks up the end date only when a download is refused. The plan marks early access only where the likes list itself says so.
- **Mangled names.** Files with a model extension in the middle of their name (`x.safetensors_1`), which ComfyUI does not list, are reported so you can fix them by hand.
- **Safety margins.** Downloads keep 2 GB free on the disk, retry up to four times, and abort if no data arrives for two minutes.

### State file

`<models>/.moflo.json` records each model file's size, date, checksum, Civitai version, base model, and title (the model's name on Civitai without the base model list at its end), plus the early access refusals. Model Preview Popup reads it to label base models and name models. It is safe to delete; the next run rebuilds what it can, but checksums are lost and have to be redone.

## HTTP routes

The ComfyUI pieces add these routes to the ComfyUI server, handy for scripts:

| Route | Returns |
| --- | --- |
| `GET /Lora.Tag.Picker/tags?name=<lora name>` | A LoRA's ranked tags, image count, and notes, as JSON |
| `GET /Model.Preview.Popup/list?folder=<folder>&filename=<file>` | A model's preview file names, the generation settings of each picture that has them, and its base model |
| `GET /Model.Preview.Popup/image?folder=<folder>&filename=<file>&name=<preview>` | One preview image (only files the list route returns) |
| `GET /image_recall/info?filename=<input image>` | What Image Recall would load for an image in the input folder, as `{text, found}` |
| `GET /image_recall/recall?filename=<input image>` | The same as structured JSON (checkpoint, LoRAs, prompts, settings, notes), plus the lists of checkpoints, LoRAs, samplers and schedulers. The settings panel uses it. |
| `GET /queue_editor/list` | The running and waiting jobs in run order: `prompt_id`, `number`, `create_time` and the API prompt of each (`?workflows=1` adds each job's embedded workflow) |
| `GET /queue_editor/job?prompt_id=<id>` | One queued job, with its embedded workflow |
| `POST /queue_editor/edit` | `{jobs: [{prompt_id, changes: [{node, input, value}], ops?, workflow?}]}`: changes waiting jobs after ComfyUI's usual check. `ops` adds or removes LoRAs: `{op: "add_lora", after, model_slot, clip_src, lora_name, strength_model, strength_clip, new_id?}` or `{op: "remove_lora", node, passthrough: {slot: input}}` (`key` instead of `passthrough` for one entry of a multi-LoRA node). Each job's result is `ok`, `invalid` (with `node_errors`), `started` or `conflict` |
| `POST /queue_editor/move` | `{prompt_id, to}` with `to` = `up`, `down`, `front`, `back` or a position from 0: reorders the waiting jobs |
| `POST /queue_editor/duplicate` | `{prompt_id, changes?, workflow?}`: queues a copy right after the job and returns `new_prompt_id` |
| `GET` / `POST /queue_editor/settings` | `{free_on_model_change}`: read or set **Free memory on model change** |
| `GET /queue_editor/history?kind=history\|favorites` | The History or Favorites entries: `id`, `key`, `time`, `name`, `prompt`, `has_workflow`, plus `favorite_keys` |
| `GET /queue_editor/history/item?kind=…&id=…` | One entry with its `extra_pnginfo` (the workflow) |
| `POST /queue_editor/history/remove` | `{id}`: removes one History entry |
| `POST /queue_editor/favorites` | `{action: "add", history_id}`, `{action: "rename", id, name}` or `{action: "remove", id}` |
| `GET /Model.Preview.Popup/bases` | The base model of every file in the filtered folders, plus labels |

Names are as ComfyUI lists them, relative to the model folder (for example `flux1_dev/x.safetensors`).

## Troubleshooting

- **A node or the popup does not appear.** Check that the folder is directly inside `custom_nodes/` (`custom_nodes/Lora.Tag.Picker/__init__.py`, not one level deeper), restart ComfyUI, and hard-reload the browser tab. The console log names any import error.
- **LoRA Tag Picker says "No LoRA loaders found upstream".** Wire `model` or `clip` from the last loader in the chain; the node only looks upstream of its own inputs.
- **A LoRA shows no tags.** Read the note under its name: no metadata, no captions, or not a `.safetensors` file. Nothing can be done for those.
- **LLM Prompt fails.** The error names the cause: a missing key (see the key table), a `base_url` whose host is not listed for the key (see the host table), a wrong `base_url`, or a server that did not answer within `timeout`.
- **A model is missing from the Model Library.** Its base model may be unticked under **Base models** in the popup.
- **moFlo says "Civitai sign-in failed".** The token is wrong or expired; make a new one.

## License

Copyright (C) 2026 Nine-Iron

Licensed under the [GNU General Public License v3.0](LICENSE) or later. You may use, modify, and redistribute this software freely, provided that anything you distribute that is built on it stays under the same license with its source available.
