"""Save Depth Map: saves depth maps as depth_00001.png, depth_00002.png, ...
and never saves the same map twice.

It keeps its own list of every map it saved: the file name, a hash of the
map's pixels, its size and, when it can find one upstream, the image file the
map was made from (name and hash). The list is user/krea2_depth/depth_maps.json,
outside the output folder, so tools that empty the output folder (pack zips
every file there and deletes it) leave it alone. It holds one section per save
folder.

A map is a duplicate when its pixels hash to one already on the list, or when
it was made from the same source file (same content, same size) as one already
on the list. A duplicate is never saved again, even if the earlier file has
since been moved or deleted; 'save_all' saves it regardless.

The number keeps counting across restarts and emptied folders: the next one is
one past the highest of the list's counter and the depth_N files in the folder.
"""

import hashlib
import json
import logging
import os
import re
import threading
import time

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths
from comfy.cli_args import args

LOG = logging.getLogger("Krea2.Depth")
LEDGER = "depth_maps.json"
LEDGER_PATH = os.path.join(folder_paths.get_user_directory(), "krea2_depth", LEDGER)
NAME_RE = re.compile(r"^depth_(\d+)\.png$")
_lock = threading.Lock()


def _folder(subfolder):
    """The save folder, kept inside ComfyUI's output folder."""
    out = os.path.realpath(folder_paths.get_output_directory())
    path = os.path.realpath(os.path.join(out, subfolder.strip().strip("/\\") or "depth"))
    if os.path.commonpath([out, path]) != out:
        raise ValueError(f"Save Depth Map: folder '{subfolder}' is outside the output folder.")
    os.makedirs(path, exist_ok=True)
    return out, path


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_all():
    """The whole list: {"version": 2, "folders": {save folder: {"next", "maps"}}}."""
    try:
        data = _read_json(LEDGER_PATH)
        if isinstance(data, dict) and isinstance(data.get("folders"), dict):
            return data
        raise ValueError("not a depth map list")
    except FileNotFoundError:
        pass
    except Exception:
        LOG.exception("Save Depth Map: %s is unreadable; starting a new list (old one kept as .bad)", LEDGER_PATH)
        try:
            os.replace(LEDGER_PATH, LEDGER_PATH + ".bad")
        except OSError:
            pass
    return {"version": 2, "folders": {}}


def _write_list(data):
    os.makedirs(os.path.dirname(LEDGER_PATH), exist_ok=True)
    tmp = LEDGER_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, LEDGER_PATH)


def _take_old_ledger(path, entry):
    """Older versions kept the list in the save folder itself. Merge it in and
    remove it (and its .tmp/.bad leftovers) from the output folder."""
    old = os.path.join(path, LEDGER)
    taken = False
    try:
        data = _read_json(old)
        if isinstance(data, dict) and isinstance(data.get("maps"), list):
            have = {(m.get("file"), m.get("map_sha256")) for m in entry["maps"]}
            entry["maps"] += [m for m in data["maps"] if (m.get("file"), m.get("map_sha256")) not in have]
            entry["next"] = max(int(entry.get("next", 1)), int(data.get("next", 1)))
            taken = True
            LOG.info("Save Depth Map: moved the list from %s to %s", old, LEDGER_PATH)
    except FileNotFoundError:
        pass
    except Exception:
        LOG.warning("Save Depth Map: could not read the old list %s; left it in place", old, exc_info=True)
    return taken, [p for p in (old, old + ".tmp", old + ".bad") if os.path.exists(p) and (taken or p != old)]


def _drop(paths):
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            LOG.warning("Save Depth Map: could not remove %s", p, exc_info=True)


def _next_number(folder, data):
    """One past the highest number used: on the list or in the folder."""
    top = int(data.get("next", 1)) - 1
    for name in os.listdir(folder):
        m = NAME_RE.match(name)
        if m:
            top = max(top, int(m.group(1)))
    return top + 1


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_source(prompt, unique_id):
    """The image file this node's input was made from: the nearest upstream node
    with an 'image' input that names a file (Load Image and the like)."""
    if not prompt or unique_id is None:
        return None
    seen, queue = set(), [str(unique_id)]
    while queue:
        nid = queue.pop(0)
        node = prompt.get(nid)
        if not isinstance(node, dict) or nid in seen:
            continue
        seen.add(nid)
        inputs = node.get("inputs") or {}
        name = inputs.get("image")
        if nid != str(unique_id) and isinstance(name, str) and name:
            try:
                if folder_paths.exists_annotated_filepath(name):
                    path = folder_paths.get_annotated_filepath(name)
                    return {"source": name, "source_sha256": _file_sha256(path)}
            except Exception:
                LOG.debug("Save Depth Map: could not read source %r", name, exc_info=True)
        for v in inputs.values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], (str, int)):
                queue.append(str(v[0]))
    return None


def _preview(arr):
    """Writes a temp-folder preview (cleared at ComfyUI startup) and returns its UI entry."""
    tmp = folder_paths.get_temp_directory()
    os.makedirs(tmp, exist_ok=True)
    name = f"depth_preview_{hashlib.sha256(arr.tobytes()).hexdigest()[:16]}.png"
    if not os.path.isfile(os.path.join(tmp, name)):
        Image.fromarray(arr).save(os.path.join(tmp, name), compress_level=1)
    return {"filename": name, "subfolder": "", "type": "temp"}


class SaveDepthMap:
    CATEGORY = "image"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "filename")
    FUNCTION = "save"
    OUTPUT_NODE = True
    DESCRIPTION = ("Saves depth maps as depth_00001.png, depth_00002.png, ... (the number keeps counting "
                   "across restarts) and never saves the same map twice: it keeps a list (user/krea2_depth/"
                   "depth_maps.json, outside the output folder) of each map's hash and the image it was made from. A map already "
                   "on the list is not saved again; tick save_all to save it regardless.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The depth map(s) to save."}),
                "save_all": ("BOOLEAN", {"default": False,
                                "tooltip": "Save even if this map (or a map from the same source image) "
                                           "was saved before. It gets a new number."}),
                "folder": ("STRING", {"default": "depth",
                           "tooltip": "Folder inside ComfyUI's output folder. The numbering and the "
                                      "list of saved maps are kept per folder."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, images, save_all, folder, **_):
        # save_all: run (and save) on every queue, even with the same map.
        return float("nan") if save_all else ""

    def save(self, images, save_all, folder, prompt=None, extra_pnginfo=None, unique_id=None):
        out_dir, path = _folder(folder)
        subfolder = os.path.relpath(path, out_dir)
        subfolder = "" if subfolder == "." else subfolder
        key = subfolder.replace(os.sep, "/") or "."
        src = _find_source(prompt, unique_id)
        single = len(images) == 1

        results, names, notes = [], [], []
        with _lock:
            everything = _load_all()
            data = everything["folders"].setdefault(key, {"next": 1, "maps": []})
            changed, leftovers = _take_old_ledger(path, data)
            for image in images:
                arr = np.clip(255.0 * image.cpu().numpy(), 0, 255).astype(np.uint8)
                h, w = int(arr.shape[0]), int(arr.shape[1])
                map_hash = hashlib.sha256(f"{arr.shape}".encode() + arr.tobytes()).hexdigest()

                dup = None
                for e in data["maps"]:
                    same_map = e.get("map_sha256") == map_hash
                    same_src = (single and src and e.get("source_sha256") == src["source_sha256"]
                                and e.get("width") == w and e.get("height") == h)
                    if same_map or same_src:
                        dup = e
                        break
                if dup and not save_all:
                    why = "same map" if dup.get("map_sha256") == map_hash else f"same source {dup.get('source')}"
                    if os.path.isfile(os.path.join(path, dup.get("file", ""))):
                        notes.append(f"already saved as {dup['file']} ({why}); not saved again")
                        results.append({"filename": dup["file"], "subfolder": subfolder, "type": "output"})
                    else:
                        # Packed away or deleted: still a duplicate. Preview it from the temp folder.
                        notes.append(f"already saved as {dup['file']} ({why}; no longer in the folder); not saved again")
                        results.append(_preview(arr))
                    names.append(dup["file"])
                    continue

                n = _next_number(path, data)
                name = f"depth_{n:05d}.png"
                png = None
                if not args.disable_metadata:
                    png = PngInfo()
                    if prompt is not None:
                        png.add_text("prompt", json.dumps(prompt))
                    for k, v in (extra_pnginfo or {}).items():
                        png.add_text(k, json.dumps(v))
                    if src:
                        png.add_text("depth_source", src["source"])
                Image.fromarray(arr).save(os.path.join(path, name), pnginfo=png, compress_level=4)

                data["maps"].append({
                    "file": name, "map_sha256": map_hash, "width": w, "height": h,
                    **(src or {}), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                })
                data["next"] = n + 1
                changed = True
                notes.append(f"saved {name}")
                results.append({"filename": name, "subfolder": subfolder, "type": "output"})
                names.append(name)
            if changed:
                _write_list(everything)
                _drop(leftovers)

        for note in notes:
            LOG.info("Save Depth Map: %s", note)
        return {"ui": {"images": results, "text": notes}, "result": (images, ", ".join(names))}
