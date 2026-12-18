"""Queue Editor for ComfyUI.

Lists the running job and every waiting job, and lets you change the waiting
ones before they run: edit any setting (seed, steps, prompt, checkpoint, LoRA
strengths...), add or remove LoRAs, reorder, duplicate or delete jobs, and set
one value on every waiting job at once.

ComfyUI itself can only list and delete queued jobs, so this adds routes that
work on the server's queue directly (see HTTP routes in the README). Edited
jobs go through the same check a new job gets (execution.validate_prompt), and
a job that starts running while you edit it is left alone.

The panel is in web/queue_editor.js. It opens from the left sidebar (Queue
Editor icon) or as a "Queue Editor" node (utils). The node is frontend-only:
it is never part of a run, so there are no Python node classes here.

Free memory on model change (on by default, a checkbox in the panel): before a
job that loads a model file the previous job did not, the worker is made to
unload every model, clear its output cache and run gc first. Otherwise the old
checkpoint/text encoder is still held while the new one loads, and on a small
GPU the next reservation fails ("VRAM reservation failed").

History and Favorites: each job is recorded as the worker starts it (so Queue
Editor edits are in it) into user/queue_editor_history.json, the last 20
different prompts, newest first (a different seed alone does not count). Favorites are copies kept in
user/queue_editor_favorites.json with no limit. Only the prompt and
extra_pnginfo (the workflow) are kept, never client ids or API keys.

Run order in the image feed: ComfyUI's job list (and so the assets panel and
image feed) sorts finished jobs by create_time. A job moved up the queue keeps
its old create_time and would sort in among older runs, so when a job starts
before one queued after it, its create_time is moved to just after the last
started job's.
"""
import copy
import hashlib
import heapq
import json
import logging
import os
import re
import threading
import time
import uuid

from aiohttp import web

import execution
import folder_paths
from server import PromptServer

BASE = "/queue_editor"
log = logging.getLogger("Queue.Editor")


def _queue():
    return PromptServer.instance.prompt_queue


def _sorted_pending(q):
    """Pending items in the order they will run (the heap itself is not sorted)."""
    return sorted(q.queue, key=lambda it: (it[0], it[1]))


def _find_pending(q, prompt_id):
    for item in q.queue:
        if item[1] == prompt_id:
            return item
    return None


def _find_running(q, prompt_id):
    for item in q.currently_running.values():
        if item[1] == prompt_id:
            return item
    return None


def _job_json(item, status, with_workflow=False):
    number, prompt_id, prompt, extra = item[:4]
    extra = extra or {}
    pnginfo = extra.get("extra_pnginfo") or {}
    out = {
        "prompt_id": prompt_id,
        "number": number,
        "status": status,
        "create_time": extra.get("create_time"),
        # Copies: the item's dicts may be read by the worker once it starts the job.
        "prompt": copy.deepcopy(prompt),
        "has_workflow": isinstance(pnginfo, dict) and isinstance(pnginfo.get("workflow"), dict),
    }
    if with_workflow:
        out["workflow"] = copy.deepcopy(pnginfo.get("workflow")) if isinstance(pnginfo, dict) else None
    return out


def _snapshot(with_workflow=False):
    q = _queue()
    with q.mutex:
        running = list(q.currently_running.values())
        pending = _sorted_pending(q)
        # Build the JSON under the lock: pending items are swapped, never changed in place,
        # but holding it keeps the two lists consistent with each other.
        return {
            "running": [_job_json(it, "running", with_workflow) for it in running],
            "pending": [_job_json(it, "pending", with_workflow) for it in pending],
        }


def _is_link(value):
    return (isinstance(value, list) and len(value) == 2
            and isinstance(value[0], str) and isinstance(value[1], int))


def _apply_changes(prompt, changes):
    """Write [{node, input, value}] into prompt (a copy). Raises ValueError on a bad change."""
    for ch in changes or []:
        if not isinstance(ch, dict) or "node" not in ch or "input" not in ch or "value" not in ch:
            raise ValueError(f"bad change {ch!r}: needs node, input and value")
        node_id, name = str(ch["node"]), str(ch["input"])
        node = prompt.get(node_id)
        if not isinstance(node, dict):
            raise ValueError(f"node {node_id} is not in this job")
        inputs = node.setdefault("inputs", {})
        if _is_link(inputs.get(name)):
            raise ValueError(f"{node.get('class_type', node_id)}.{name} is wired to another node "
                             f"and cannot be set")
        if _is_link(ch["value"]):
            raise ValueError(f"{node.get('class_type', node_id)}.{name}: links cannot be set here")
        inputs[name] = ch["value"]


def _new_node_id(prompt, wanted=None):
    taken = {k.split(":")[0] for k in prompt}
    if wanted is not None and str(wanted) not in taken and str(wanted).isdigit():
        return str(wanted)
    nums = [int(k) for k in taken if k.isdigit()]
    return str(max(nums, default=0) + 1)


def _rewire(prompt, old, new, skip=None):
    """Point every input that reads output old=[id, slot] at new instead."""
    for nid, node in prompt.items():
        if nid == skip:
            continue
        inputs = node.get("inputs") or {}
        for name, value in inputs.items():
            if _is_link(value) and value[0] == old[0] and value[1] == old[1]:
                inputs[name] = list(new)


def _op_add_lora(prompt, op):
    after = str(op.get("after"))
    if after not in prompt:
        raise ValueError(f"node {after} is not in this job")
    try:
        model_src = [after, int(op["model_slot"])]
    except (KeyError, TypeError, ValueError):
        raise ValueError("add_lora needs model_slot")
    clip_src = op.get("clip_src")
    if clip_src is not None:
        if not (isinstance(clip_src, list) and len(clip_src) == 2 and str(clip_src[0]) in prompt):
            raise ValueError(f"bad clip_src {clip_src!r}")
        clip_src = [str(clip_src[0]), int(clip_src[1])]
    lora = op.get("lora_name")
    if not isinstance(lora, str) or not lora:
        raise ValueError("add_lora needs lora_name")
    sm = float(op.get("strength_model", 1.0))
    new_id = _new_node_id(prompt, op.get("new_id"))
    _rewire(prompt, model_src, [new_id, 0])
    if clip_src is not None:
        _rewire(prompt, clip_src, [new_id, 1])
        prompt[new_id] = {"class_type": "LoraLoader", "_meta": {"title": "Load LoRA"}, "inputs": {
            "model": model_src, "clip": clip_src, "lora_name": lora,
            "strength_model": sm, "strength_clip": float(op.get("strength_clip", sm))}}
    else:
        prompt[new_id] = {"class_type": "LoraLoaderModelOnly", "_meta": {"title": "LoraLoaderModelOnly"},
                          "inputs": {"model": model_src, "lora_name": lora, "strength_model": sm}}
    return new_id


def _op_remove_lora(prompt, op):
    nid = str(op.get("node"))
    node = prompt.get(nid)
    if not isinstance(node, dict):
        raise ValueError(f"node {nid} is not in this job")
    key = op.get("key")
    inputs = node.get("inputs") or {}
    if key is not None:  # one entry of a multi-LoRA node (rgthree Power Lora Loader)
        if not isinstance(inputs.get(key), dict):
            raise ValueError(f"{node.get('class_type')} has no LoRA entry {key}")
        del inputs[key]
        return
    passthrough = op.get("passthrough") or {}
    routes = {}
    for slot, input_name in passthrough.items():
        src = inputs.get(input_name)
        if not _is_link(src):
            raise ValueError(f"cannot remove {node.get('class_type')}: its {input_name} input is not wired")
        routes[int(slot)] = src
    for other_id, other in prompt.items():
        for name, value in (other.get("inputs") or {}).items():
            if _is_link(value) and value[0] == nid and value[1] not in routes:
                raise ValueError(f"cannot remove {node.get('class_type')}: output {value[1]} feeds "
                                 f"{other.get('class_type', other_id)}.{name}")
    del prompt[nid]
    for slot, src in routes.items():
        _rewire(prompt, [nid, slot], src)


def _apply_ops(prompt, ops):
    """Structural edits: [{op: 'add_lora' | 'remove_lora', ...}]. Returns ids of added nodes."""
    added = []
    for op in ops or []:
        kind = op.get("op") if isinstance(op, dict) else None
        if kind == "add_lora":
            added.append(_op_add_lora(prompt, op))
        elif kind == "remove_lora":
            _op_remove_lora(prompt, op)
        else:
            raise ValueError(f"unknown op {kind!r}")
    return added


async def _prepare(item, job, new_id):
    """Apply a job's changes and workflow to copies of item's prompt and extra_data, then
    validate. Returns (result_dict, prompt, extra, outputs); prompt is None if it failed."""
    prompt = copy.deepcopy(item[2])
    extra = copy.deepcopy(item[3])
    pid = item[1]
    try:
        _apply_changes(prompt, job.get("changes"))
        added = _apply_ops(prompt, job.get("ops"))
    except (ValueError, TypeError, KeyError) as exc:
        return {"prompt_id": pid, "result": "invalid", "error": str(exc), "node_errors": {}}, None, None, None
    workflow = job.get("workflow")
    if isinstance(workflow, dict):
        pnginfo = extra.get("extra_pnginfo")
        if isinstance(pnginfo, dict):
            pnginfo["workflow"] = workflow
    try:
        valid = await execution.validate_prompt(new_id, prompt, list(item[4]) if len(item) > 4 else None)
    except Exception as exc:  # a node's own check blew up
        log.exception("validate_prompt failed")
        return {"prompt_id": pid, "result": "invalid", "error": f"check failed: {exc}",
                "node_errors": {}}, None, None, None
    if not valid[0]:
        err = valid[1] or {}
        msg = err.get("message", "invalid") if isinstance(err, dict) else str(err)
        details = err.get("details") if isinstance(err, dict) else None
        if details:
            msg = f"{msg}: {details}"
        return {"prompt_id": pid, "result": "invalid", "error": msg, "node_errors": valid[3]}, None, None, None
    # ops_applied lets the panel tell this server from an older one that ignored ops.
    return ({"prompt_id": pid, "result": "ok", "ops_applied": len(job.get("ops") or []), "added": added},
            prompt, extra, valid[2])


async def _edit_one(job):
    pid = job.get("prompt_id")
    q = _queue()
    with q.mutex:
        item = _find_pending(q, pid)
    if item is None:
        return {"prompt_id": pid, "result": "started",
                "error": "this job has already started or is no longer in the queue; nothing was changed"}
    result, prompt, extra, outputs = await _prepare(item, job, pid)
    if prompt is None:
        return result
    with q.mutex:
        current = _find_pending(q, pid)
        if current is None:
            return {"prompt_id": pid, "result": "started",
                    "error": "this job started while it was being checked; nothing was changed"}
        if current[2] is not item[2]:  # moves rebuild the tuple but keep the prompt
            return {"prompt_id": pid, "result": "conflict",
                    "error": "this job was changed somewhere else in the meantime; reload and try again"}
        new_item = current[:2] + (prompt, extra, outputs) + current[5:]
        q.queue[q.queue.index(current)] = new_item
        heapq.heapify(q.queue)
        q.server.queue_updated()
    return result


async def edit(request):
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "body must be JSON"}, status=400)
    jobs = data.get("jobs") if isinstance(data, dict) else None
    if not isinstance(jobs, list):
        return web.json_response({"error": "expected {jobs: [{prompt_id, changes?, ops?, workflow?}]}"}, status=400)
    results = [await _edit_one(job if isinstance(job, dict) else {}) for job in jobs]
    return web.json_response({"results": results})


async def move(request):
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "body must be JSON"}, status=400)
    pid, to = data.get("prompt_id"), data.get("to")
    q = _queue()
    with q.mutex:
        items = _sorted_pending(q)
        idx = next((i for i, it in enumerate(items) if it[1] == pid), None)
        if idx is None:
            return web.json_response({"result": "started",
                                      "error": "this job has already started or is no longer queued"})
        last = len(items) - 1
        targets = {"up": idx - 1, "down": idx + 1, "front": 0, "back": last}
        if isinstance(to, int) and not isinstance(to, bool):
            new = to
        elif to in targets:
            new = targets[to]
        else:
            return web.json_response({"error": "to must be up, down, front, back or a position"}, status=400)
        new = max(0, min(last, new))
        if new != idx:
            numbers = [it[0] for it in items]
            items.insert(new, items.pop(idx))
            # Hand the same numbers back out in the new order: jobs queued later still go last.
            q.queue = [(numbers[i],) + it[1:] for i, it in enumerate(items)]
            heapq.heapify(q.queue)
            q.server.queue_updated()
    return web.json_response({"result": "ok", "position": new})


async def duplicate(request):
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "body must be JSON"}, status=400)
    pid = data.get("prompt_id")
    q = _queue()
    with q.mutex:
        item = _find_pending(q, pid) or _find_running(q, pid)
    if item is None:
        return web.json_response({"prompt_id": pid, "result": "gone",
                                  "error": "that job is no longer in the queue"})
    new_id = str(uuid.uuid4())
    result, prompt, extra, outputs = await _prepare(item, data, new_id)
    if prompt is None:
        return web.json_response(result)
    extra["create_time"] = int(time.time() * 1000)
    with q.mutex:
        items = _sorted_pending(q)
        idx = next((i for i, it in enumerate(items) if it[1] == pid), None)
        if idx is None:
            # Running (or just started): the copy goes to the front of the waiting jobs.
            number = items[0][0] - 1 if items else item[0] + 0.5
        elif idx + 1 < len(items):
            number = (items[idx][0] + items[idx + 1][0]) / 2
        else:
            number = items[idx][0] + 0.5
        tail = tuple(copy.deepcopy(x) for x in item[5:])
        q.put((number, new_id, prompt, extra, outputs) + tail)
    return web.json_response({"prompt_id": pid, "result": "ok", "new_prompt_id": new_id})


async def list_jobs(request):
    return web.json_response(_snapshot(with_workflow=request.query.get("workflows") == "1"))


async def get_job(request):
    pid = request.query.get("prompt_id")
    q = _queue()
    with q.mutex:
        item = _find_pending(q, pid)
        status = "pending"
        if item is None:
            item, status = _find_running(q, pid), "running"
        if item is None:
            return web.json_response({"error": "not in the queue"}, status=404)
        return web.json_response(_job_json(item, status, with_workflow=True))


# ---- free memory when the next job loads a different model ------------------

_SETTINGS_FILE = os.path.join(folder_paths.get_user_directory(), "queue_editor.json")
_MODEL_EXT = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft")
_LORA = re.compile(r"lora", re.I)


def _load_settings():
    try:
        with open(_SETTINGS_FILE) as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = {}
    return {"free_on_model_change": bool(data.get("free_on_model_change", True))}


_settings = _load_settings()


def _save_settings():
    tmp = _SETTINGS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_settings, f, indent=1)
    os.replace(tmp, _SETTINGS_FILE)


def _model_files(prompt):
    """Model files a job loads: literal file-name inputs, LoRAs left out (they
    are patches on a loaded model and cost almost nothing to swap)."""
    files = set()
    for node in prompt.values():
        if not isinstance(node, dict) or _LORA.search(str(node.get("class_type", ""))):
            continue
        for name, value in (node.get("inputs") or {}).items():
            if isinstance(value, str) and not _LORA.search(name) and value.lower().endswith(_MODEL_EXT):
                files.add(value)
    return frozenset(files)


# ---- history and favorites ---------------------------------------------------

_HISTORY_FILE = os.path.join(folder_paths.get_user_directory(), "queue_editor_history.json")
_FAVORITES_FILE = os.path.join(folder_paths.get_user_directory(), "queue_editor_favorites.json")
_HISTORY_MAX = 20
_store_lock = threading.Lock()


def _load_list(path):
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    return [e for e in data if isinstance(e, dict) and "id" in e] if isinstance(data, list) else []


def _save_list(path, entries):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(entries, f)
    os.replace(tmp, path)


_lists = {"history": _load_list(_HISTORY_FILE), "favorites": _load_list(_FAVORITES_FILE)}
_files = {"history": _HISTORY_FILE, "favorites": _FAVORITES_FILE}


_SEED = re.compile(r"^(seed|noise_seed)$")


def _prompt_key(prompt):
    """Same key = same history entry. Seeds are left out, so runs that differ only
    in seed count as one workflow (the newest run's seed is the one kept)."""
    stripped = {}
    for nid, node in (prompt or {}).items():
        if isinstance(node, dict) and isinstance(node.get("inputs"), dict):
            node = {**node, "inputs": {k: v for k, v in node["inputs"].items()
                                       if not (_SEED.match(k) and not _is_link(v))}}
        stripped[nid] = node
    return hashlib.sha1(json.dumps(stripped, sort_keys=True, default=str).encode()).hexdigest()


def _rekey():
    """Entries saved under an older key rule get the current one; history duplicates collapse
    into the newest."""
    seen = set()
    hist = []
    for e in _lists["history"]:
        e["key"] = _prompt_key(e.get("prompt"))
        if e["key"] not in seen:
            seen.add(e["key"])
            hist.append(e)
    _lists["history"] = hist
    for e in _lists["favorites"]:
        e["key"] = _prompt_key(e.get("prompt"))


_rekey()


def _record_history(item):
    """Put a starting job at the top of the history; an earlier run with the same key is dropped."""
    prompt, extra = item[2], item[3] or {}
    pnginfo = extra.get("extra_pnginfo")
    entry = {
        "id": str(uuid.uuid4()),
        "key": _prompt_key(prompt),
        "time": int(time.time() * 1000),
        "prompt": copy.deepcopy(prompt),
        # Only the PNG metadata (the workflow): never client_id or API keys.
        "extra_pnginfo": copy.deepcopy(pnginfo) if isinstance(pnginfo, dict) else None,
    }
    with _store_lock:
        hist = [e for e in _lists["history"] if e.get("key") != entry["key"]]
        hist.insert(0, entry)
        del hist[_HISTORY_MAX:]
        _lists["history"] = hist
        _save_list(_HISTORY_FILE, hist)


def _light(entry):
    pnginfo = entry.get("extra_pnginfo") or {}
    return {"id": entry["id"], "key": entry.get("key"), "time": entry.get("time"), "name": entry.get("name"),
            "prompt": entry.get("prompt"), "has_workflow": isinstance(pnginfo.get("workflow"), dict)}


def _kind(value):
    return value if value in _lists else None


async def history_list(request):
    kind = _kind(request.query.get("kind", "history"))
    if kind is None:
        return web.json_response({"error": "kind must be history or favorites"}, status=400)
    with _store_lock:
        out = [_light(e) for e in _lists[kind]]
        fav_keys = sorted({e.get("key") for e in _lists["favorites"]})
    return web.json_response({"entries": out, "favorite_keys": fav_keys})


async def history_item(request):
    kind = _kind(request.query.get("kind", "history"))
    pid = request.query.get("id")
    with _store_lock:
        entry = next((e for e in _lists.get(kind) or [] if e["id"] == pid), None)
        entry = copy.deepcopy(entry)
    if entry is None:
        return web.json_response({"error": "that entry is gone"}, status=404)
    return web.json_response(entry)


async def _body(request):
    try:
        data = await request.json()
    except Exception:
        return None
    return data if isinstance(data, dict) else None


async def history_remove(request):
    data = await _body(request)
    if data is None:
        return web.json_response({"error": "expected JSON"}, status=400)
    with _store_lock:
        _lists["history"] = [e for e in _lists["history"] if e["id"] != data.get("id")]
        try:
            _save_list(_HISTORY_FILE, _lists["history"])
        except OSError as ex:
            return web.json_response({"error": f"could not save: {ex}"}, status=500)
    return web.json_response({"result": "ok"})


async def favorites_edit(request):
    data = await _body(request)
    if data is None:
        return web.json_response({"error": "expected JSON"}, status=400)
    action = data.get("action")
    with _store_lock:
        favs = _lists["favorites"]
        if action == "add":
            src = next((e for e in _lists["history"] if e["id"] == data.get("history_id")), None)
            if src is None:
                return web.json_response({"error": "that history entry is gone"})
            if any(e.get("key") == src.get("key") for e in favs):
                return web.json_response({"result": "ok", "already": True})
            fav = copy.deepcopy(src)
            fav["id"] = str(uuid.uuid4())
            favs.insert(0, fav)
        elif action == "rename":
            fav = next((e for e in favs if e["id"] == data.get("id")), None)
            if fav is None:
                return web.json_response({"error": "that favorite is gone"})
            name = str(data.get("name") or "").strip()
            if name:
                fav["name"] = name[:200]
            else:
                fav.pop("name", None)
        elif action == "remove":
            _lists["favorites"] = favs = [e for e in favs if e["id"] != data.get("id")]
        else:
            return web.json_response({"error": "action must be add, rename or remove"}, status=400)
        try:
            _save_list(_FAVORITES_FILE, favs)
        except OSError as ex:
            return web.json_response({"error": f"could not save: {ex}"}, status=500)
    return web.json_response({"result": "ok"})


# ---- the queue hook ------------------------------------------------------------

class _QueueHook:
    """Wraps PromptQueue.get, which the worker calls (timeout=0) when it can start a job.

    Free memory on model change: if the next job loads a file the last one did
    not, set ComfyUI's own free_memory flag (what POST /free does) and answer
    "nothing yet". With no job running, the worker then unloads models, resets
    its cache and runs gc, and asks again, and this time gets the job.

    For each job handed out: keep create_time in run order (see the module
    docstring) and record the job in the history."""

    def __init__(self, q):
        self.q = q
        self.orig = q.get
        self.last = None       # model files of the last job handed to the worker
        self.waiting = False   # flag set, worker has not consumed it yet
        self.last_ct = 0       # create_time of the last job handed to the worker
        q.get = self.get

    def get(self, timeout=None):
        q = self.q
        with q.mutex:
            if q.queue and _settings["free_on_model_change"]:
                if self.waiting:
                    if "free_memory" in q.flags:
                        return None
                    self.waiting = False    # flag consumed: memory was freed
                    self.last = None
                elif self.last:
                    new = _model_files(q.queue[0][2]) - self.last
                    if new:
                        logging.info("[Queue Editor] next job loads %s; freeing memory first",
                                     ", ".join(sorted(os.path.basename(f) for f in new)))
                        self.waiting = True
                        q.set_flag("free_memory", True)
                        return None
        got = self.orig(timeout)
        if got is not None:
            item = got[0]
            files = _model_files(item[2])
            if files:
                self.last = files
            try:
                extra = item[3]
                ct = extra.get("create_time") if isinstance(extra, dict) else None
                if isinstance(ct, (int, float)) and not isinstance(ct, bool):
                    if ct <= self.last_ct:
                        extra["create_time"] = ct = self.last_ct + 1
                    self.last_ct = ct
            except Exception:
                log.exception("could not keep create_time in run order")
            try:
                _record_history(item)
            except Exception:
                log.exception("could not record the job in the history")
        return got


try:
    _free_on_switch = _QueueHook(_queue())
except Exception:
    logging.exception("[Queue Editor] could not hook the queue; free-on-model-change and history are off")
    _free_on_switch = None


async def get_settings(request):
    return web.json_response({**_settings, "available": _free_on_switch is not None})


async def set_settings(request):
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "expected JSON"}, status=400)
    if "free_on_model_change" in body:
        _settings["free_on_model_change"] = bool(body["free_on_model_change"])
        try:
            _save_settings()
        except OSError as ex:
            return web.json_response({"error": f"could not save: {ex}"}, status=500)
    return web.json_response({**_settings, "available": _free_on_switch is not None})


_routes = PromptServer.instance.routes
_routes.get(f"{BASE}/list")(list_jobs)
_routes.get(f"{BASE}/job")(get_job)
_routes.post(f"{BASE}/edit")(edit)
_routes.post(f"{BASE}/move")(move)
_routes.post(f"{BASE}/duplicate")(duplicate)
_routes.get(f"{BASE}/settings")(get_settings)
_routes.post(f"{BASE}/settings")(set_settings)
_routes.get(f"{BASE}/history")(history_list)
_routes.get(f"{BASE}/history/item")(history_item)
_routes.post(f"{BASE}/history/remove")(history_remove)
_routes.post(f"{BASE}/favorites")(favorites_edit)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
