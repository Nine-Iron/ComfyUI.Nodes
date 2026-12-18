// Queue Editor: list the running and waiting jobs and change the waiting ones.
// One panel (buildPanel) shown two ways: a left-sidebar tab and a frontend-only
// "Queue Editor" node (utils). The server side is Queue.Editor/__init__.py.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const BASE = "/queue_editor";
const SEP = "\u0001";
const SEED_RE = /^(seed|noise_seed)$/;
const KEY_RE = new RegExp("^(" + [
  "seed", "noise_seed", "steps", "cfg", "guidance", "sampler_name", "scheduler", "denoise",
  "text", "text_g", "text_l", "prompt", "positive", "negative",
  "ckpt_name", "unet_name", "clip_name\\d*", "vae_name", "lora_name", "lora_\\d+", "strength_model", "strength_clip",
  "width", "height", "batch_size", "shift", "max_shift", "base_shift", "filename_prefix",
].join("|") + ")$");
const TEXT_NAMES = ["text", "text_g", "text_l", "prompt", "positive", "string", "value", "template"];

// ---------------------------------------------------------------- helpers
function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null) continue;
    if (k === "class") e.className = v;
    else if (k === "style") Object.assign(e.style, v);
    else if (k.startsWith("on") && typeof v === "function") e.addEventListener(k.slice(2), v);
    else if (k in e) e[k] = v;
    else e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) e.append(c.nodeType ? c : String(c));
  return e;
}
const btn = (label, title, onclick, extra = {}) =>
  h("button", { class: "qe-btn", textContent: label, title, onclick, ...extra });

const isLink = (v) => Array.isArray(v) && v.length === 2 && typeof v[0] === "string" && typeof v[1] === "number";
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const clone = (v) => (v === undefined ? v : JSON.parse(JSON.stringify(v)));
const cmpId = (a, b) => {
  const pa = String(a).split(":").map(Number), pb = String(b).split(":").map(Number);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const d = (pa[i] ?? -1) - (pb[i] ?? -1);
    if (d) return d;
  }
  return 0;
};
const stem = (p) => String(p).split(/[\\/]/).pop().replace(/\.(safetensors|ckpt|pt|pth|bin|gguf|sft)$/i, "");
const fmt = (v) => (typeof v === "number" && !Number.isInteger(v) ? String(Number(v.toFixed(3))) : String(v));
function short(v, n = 40) {
  const s = typeof v === "string" ? v : JSON.stringify(v);
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}
const nodeTitle = (id, node) => node?._meta?.title || node?.class_type || `#${id}`;

async function getJSON(path) {
  const r = await api.fetchApi(path);
  let data = null;
  try { data = await r.json(); } catch { /* empty body */ }
  if (!r.ok) throw new Error(data?.error?.message ?? data?.error ?? `${r.status} ${r.statusText}`);
  return data;
}
async function post(path, body) {
  const r = await api.fetchApi(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  let data = null;
  try { data = await r.json(); } catch { /* ComfyUI's /queue and /interrupt answer with no body */ }
  if (!r.ok) throw new Error(data?.error?.message ?? data?.error ?? `${r.status} ${r.statusText}`);
  return data;
}

// ---------------------------------------------------------------- node definitions
let DEFS = null;
let defsPromise = null;
function loadDefs() {
  defsPromise ??= api.getNodeDefs()
    .then((d) => (DEFS = d || {}))
    .catch(() => { defsPromise = null; return {}; });
  return defsPromise;
}
function specOf(classType, name) {
  const inp = DEFS?.[classType]?.input;
  return inp?.required?.[name] ?? inp?.optional?.[name] ?? null;
}
function kindOf(spec, value) {
  if (spec) {
    const [t, o = {}] = spec;
    if (Array.isArray(t)) return { kind: "combo", options: t, o };
    if (t === "COMBO") return { kind: "combo", options: o.options ?? [], o };
    if (t === "INT" || t === "FLOAT") return { kind: "number", int: t === "INT", o };
    if (t === "BOOLEAN") return { kind: "bool", o };
    if (t === "STRING") return { kind: o.multiline ? "text" : "string", o };
  }
  if (typeof value === "boolean") return { kind: "bool", o: {} };
  // No definition to go by: never round. A strength of 1 looks like an integer but takes 1.3.
  if (typeof value === "number") return { kind: "number", int: false, o: {} };
  if (typeof value === "string") return { kind: value.length > 60 || value.includes("\n") ? "text" : "string", o: {} };
  if (value && typeof value === "object" && !Array.isArray(value)) return { kind: "dict", o: {} };
  return { kind: "json", o: {} };
}
function loraList() {
  const k = kindOf(specOf("LoraLoader", "lora_name"), "");
  return k.kind === "combo" ? k.options : null;
}

// ---------------------------------------------------------------- shared queue data
const store = {
  data: { running: [], pending: [] },
  error: null,
  listeners: new Set(),
  progressListeners: new Set(),
  progress: new Map(),
  timer: null,
  seq: 0,
  subscribe(fn) {
    this.listeners.add(fn);
    this.refresh();
    return () => this.listeners.delete(fn);
  },
  onProgress(fn) {
    this.progressListeners.add(fn);
    return () => this.progressListeners.delete(fn);
  },
  schedule(ms = 200) {
    if (!this.listeners.size) return;
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.refresh(), ms);
  },
  async refresh() {
    if (!this.listeners.size) return;
    const seq = ++this.seq;
    try {
      const data = await getJSON(`${BASE}/list`);
      if (seq !== this.seq) return;
      for (const j of [...data.running, ...data.pending]) j.sig = `${j.status}|${JSON.stringify(j.prompt)}`;
      this.data = data;
      this.error = null;
    } catch (e) {
      if (seq !== this.seq) return;
      this.error = `Could not read the queue: ${e.message || e}. Is the Queue.Editor folder installed and ComfyUI restarted?`;
    }
    for (const fn of this.listeners) {
      try { fn(); } catch (e) { console.error("[Queue Editor]", e); }
    }
  },
};
for (const ev of ["status", "execution_start", "execution_success", "execution_error", "execution_interrupted"]) {
  api.addEventListener(ev, () => store.schedule());
}
const historyListeners = new Set();
api.addEventListener("execution_start", () => { for (const fn of historyListeners) fn(); });
api.addEventListener("progress", ({ detail }) => {
  if (!detail?.prompt_id) return;
  store.progress.set(detail.prompt_id, detail);
  for (const fn of store.progressListeners) fn(detail);
});

// ---------------------------------------------------------------- job summary
function summarize(prompt) {
  const ids = Object.keys(prompt || {}).sort(cmpId);
  const inputs = (id) => prompt[id]?.inputs || {};
  const lit = (v) => v !== undefined && v !== null && !isLink(v);
  const first = (names) => {
    for (const id of ids) for (const n of names) if (lit(inputs(id)[n])) return inputs(id)[n];
    return undefined;
  };
  const parts = [];
  const ckpt = first(["ckpt_name", "unet_name"]);
  if (ckpt) parts.push(stem(ckpt));

  const loras = [];
  for (const id of ids) {
    const inp = inputs(id);
    if (lit(inp.lora_name) && inp.lora_name !== "None") {
      const s = lit(inp.strength_model) ? inp.strength_model : 1;
      if (s !== 0) loras.push(`${stem(inp.lora_name)} ${fmt(s)}`);
    }
    for (const v of Object.values(inp)) {
      if (v && typeof v === "object" && !Array.isArray(v) && typeof v.lora === "string" && v.lora !== "None"
          && v.on !== false && v.strength !== 0) {
        loras.push(`${stem(v.lora)} ${fmt(v.strength ?? 1)}`);
      }
    }
  }
  if (loras.length) parts.push(loras.length === 1 ? loras[0] : `${loras.length} LoRAs`);

  const seed = first(["seed", "noise_seed"]);
  if (seed !== undefined) parts.push(`seed ${seed}`);
  const steps = first(["steps"]);
  if (steps !== undefined) parts.push(`${steps} steps`);
  const cfg = first(["cfg"]);
  if (cfg !== undefined) parts.push(`cfg ${fmt(cfg)}`);
  const sampler = first(["sampler_name"]), sched = first(["scheduler"]);
  if (sampler || sched) parts.push([sampler, sched].filter(Boolean).join("/"));
  const denoise = first(["denoise"]);
  if (typeof denoise === "number" && denoise < 1) parts.push(`denoise ${fmt(denoise)}`);
  for (const id of ids) {
    const { width, height } = inputs(id);
    if (typeof width === "number" && typeof height === "number") { parts.push(`${width}×${height}`); break; }
  }
  return { line: parts.join(" · ") || "(no settings found)", loras, text: positiveText(prompt, ids) };
}

function positiveText(prompt, ids) {
  const textOf = (node) => {
    for (const n of TEXT_NAMES) {
      const v = node?.inputs?.[n];
      if (typeof v === "string" && v.trim()) return v;
    }
    return null;
  };
  for (const id of ids) {
    const start = prompt[id]?.inputs?.positive;
    if (!isLink(start)) continue;
    const seen = new Set();
    let frontier = [start[0]];
    for (let depth = 0; depth < 8 && frontier.length; depth++) {
      const next = [];
      for (const nid of frontier) {
        if (seen.has(nid)) continue;
        seen.add(nid);
        const t = textOf(prompt[nid]);
        if (t) return t;
        for (const v of Object.values(prompt[nid]?.inputs || {})) if (isLink(v)) next.push(v[0]);
      }
      frontier = next;
    }
  }
  for (const id of ids) {
    if (/TextEncode/i.test(prompt[id]?.class_type || "")) {
      const t = textOf(prompt[id]);
      if (t) return t;
    }
  }
  return "";
}

// ---------------------------------------------------------------- saved workflow (PNG metadata)
function findWfNode(wf, apiId) {
  const parts = String(apiId).split(":");
  const subs = wf?.definitions?.subgraphs ?? [];
  let nodes = wf?.nodes;
  for (let i = 0; i < parts.length - 1; i++) {
    const n = nodes?.find((x) => String(x.id) === parts[i]);
    nodes = subs.find((s) => s.id === n?.type)?.nodes;
  }
  return nodes?.find((x) => String(x.id) === parts[parts.length - 1]) ?? null;
}

// Set widget values on a copy of the workflow so the PNG's embedded workflow matches the edit.
// A throwaway node of the same type does the widget bookkeeping (order, control_after_generate).
function patchWorkflow(wf, changes) {
  if (!wf) return { workflow: undefined, missed: [] };
  const out = clone(wf);
  const missed = patchInPlace(out, changes);
  return { workflow: out, missed: [...new Set(missed)] };
}

function throwaway(type, fn) {
  let tmp = null;
  try {
    tmp = window.LiteGraph?.createNode?.(type);
    if (!tmp) throw new Error(`unknown node type ${type}`);
    return fn(tmp);
  } finally {
    try {
      for (const w of tmp?.widgets ?? []) w.onRemove?.();
      tmp?.onRemoved?.();
    } catch { /* best effort */ }
  }
}

// Returns the inputs it could not set.
function patchInPlace(out, changes) {
  const missed = [];
  const byNode = new Map();
  for (const ch of changes) {
    if (!byNode.has(String(ch.node))) byNode.set(String(ch.node), []);
    byNode.get(String(ch.node)).push(ch);
  }
  for (const [id, list] of byNode) {
    const sn = findWfNode(out, id);
    if (!sn) { missed.push(...list.map((c) => c.input)); continue; }
    if (sn.widgets_values && typeof sn.widgets_values === "object" && !Array.isArray(sn.widgets_values)) {
      for (const c of list) sn.widgets_values[c.input] = clone(c.value);
      continue;
    }
    try {
      throwaway(sn.type, (tmp) => {
        tmp.configure(clone(sn));
        for (const c of list) {
          const w = tmp.widgets?.find((x) => x.name === c.input);
          if (w) w.value = clone(c.value);
          else missed.push(c.input);
        }
        const ser = tmp.serialize();
        if (Array.isArray(ser.widgets_values) || (ser.widgets_values && typeof ser.widgets_values === "object")) {
          sn.widgets_values = ser.widgets_values;
        } else {
          missed.push(...list.map((c) => c.input));
        }
      });
    } catch {
      missed.push(...list.map((c) => c.input));
    }
  }
  return missed;
}

// ---- LoRA add/remove in the saved workflow (top-level graph only; subgraphs are left alone)
const linkAt = {
  id: (l) => (Array.isArray(l) ? l[0] : l.id),
  origin: (l) => (Array.isArray(l) ? l[1] : l.origin_id),
  slot: (l) => (Array.isArray(l) ? l[2] : l.origin_slot),
  setOrigin(l, id, slot) {
    if (Array.isArray(l)) { l[1] = id; l[2] = slot; } else { l.origin_id = id; l.origin_slot = slot; }
  },
};

function wfMaxNodeId(wf) {
  return Math.max(0, wf?.last_node_id ?? 0, wf?.state?.lastNodeId ?? 0,
    ...(wf?.nodes ?? []).map((n) => Number(n.id) || 0));
}

function wfAddLora(wf, op) {
  if (String(op.after).includes(":") || String(op.clip_src?.[0] ?? "").includes(":")) return false;
  const { nodes, links } = wf;
  if (!Array.isArray(nodes) || !Array.isArray(links)) return false;
  const after = nodes.find((n) => String(n.id) === String(op.after));
  if (!after) return false;
  const cls = op.clip_src ? "LoraLoader" : "LoraLoaderModelOnly";
  const ser = throwaway(cls, (tmp) => {
    const vals = { lora_name: op.lora_name, strength_model: op.strength_model, strength_clip: op.strength_clip };
    for (const w of tmp.widgets ?? []) if (w.name in vals) w.value = vals[w.name];
    return tmp.serialize();
  });
  ser.id = Number(op.new_id);
  ser.mode = 0;
  ser.pos = [after.pos?.[0] ?? 0, (after.pos?.[1] ?? 0) + (after.size?.[1] ?? 100) + 60];
  let nextLink = Math.max(0, wf.last_link_id ?? 0, wf.state?.lastLinkId ?? 0, ...links.map(linkAt.id)) + 1;
  const arrays = !links.length || Array.isArray(links[0]);
  const splice = (src, srcSlot, inName, outSlot) => {
    const inIdx = ser.inputs?.findIndex((i) => i.name === inName) ?? -1;
    const out = ser.outputs?.[outSlot];
    if (inIdx < 0 || !out) throw new Error(`no ${inName} slot`);
    const moved = links.filter((l) => linkAt.origin(l) === src.id && linkAt.slot(l) === srcSlot);
    for (const l of moved) linkAt.setOrigin(l, ser.id, outSlot);
    out.links = moved.map(linkAt.id);
    const id = nextLink++;
    links.push(arrays ? [id, src.id, srcSlot, ser.id, inIdx, out.type]
      : { id, origin_id: src.id, origin_slot: srcSlot, target_id: ser.id, target_slot: inIdx, type: out.type });
    ser.inputs[inIdx].link = id;
    if (src.outputs?.[srcSlot]) src.outputs[srcSlot].links = [id];
  };
  splice(after, op.model_slot, "model", 0);
  if (op.clip_src) {
    const cn = nodes.find((n) => String(n.id) === String(op.clip_src[0]));
    if (!cn) throw new Error("clip source not in workflow");
    splice(cn, op.clip_src[1], "clip", 1);
  }
  nodes.push(ser);
  if ("last_node_id" in wf) wf.last_node_id = Math.max(wf.last_node_id, ser.id);
  if ("last_link_id" in wf) wf.last_link_id = nextLink - 1;
  if (wf.state) {
    wf.state.lastNodeId = Math.max(wf.state.lastNodeId ?? 0, ser.id);
    wf.state.lastLinkId = nextLink - 1;
  }
  return true;
}

function wfApplyOp(wf, op) {
  if (op.op === "add_lora") {
    const copy = clone(wf);
    if (!wfAddLora(copy, op)) return false;
    Object.assign(wf, copy);
    return true;
  }
  if (op.op === "remove_lora") {
    if (op.key) {  // a multi-LoRA node: the saved workflow shows the entry switched off
      return patchInPlace(wf, [{ node: op.node, input: op.key, value: { ...op._value, on: false } }]).length === 0;
    }
    const sn = findWfNode(wf, op.node);
    if (!sn) return false;
    sn.mode = 4; // bypassed: passes model/clip through, the same as removing it
    return true;
  }
  return false;
}
const opLabel = (op) => (op.op === "add_lora" ? `added LoRA ${stem(op.lora_name)}` : "removed LoRA");

// The job's saved workflow with changes and ops applied. Also gives each added node an id
// (op.new_id) free in both the job and its workflow, so later edits find it in both.
async function workflowFor(pid, changes, ops = [], prompt = null, hasWorkflow = true) {
  let wf = null;
  let failed = false;
  if (hasWorkflow) {
    try { wf = (await getJSON(`${BASE}/job?prompt_id=${encodeURIComponent(pid)}`)).workflow ?? null; }
    catch { failed = true; }
  }
  let next = Math.max(wfMaxNodeId(wf), ...Object.keys(prompt || {}).map((k) => Number(k.split(":")[0]) || 0)) + 1;
  for (const op of ops) if (op.op === "add_lora") op.new_id = String(next++);
  if (!wf) {
    return { workflow: undefined, missed: failed ? [...changes.map((c) => c.input), ...ops.map(opLabel)] : [] };
  }
  const { workflow, missed } = patchWorkflow(wf, changes);
  for (const op of ops) {
    let ok = false;
    try { ok = wfApplyOp(workflow, op); } catch { ok = false; }
    if (!ok) missed.push(opLabel(op));
  }
  return { workflow, missed };
}

function newSeedChanges(prompt) {
  const changes = [];
  for (const [id, node] of Object.entries(prompt || {})) {
    for (const [name, v] of Object.entries(node.inputs || {})) {
      if (!SEED_RE.test(name) || typeof v !== "number") continue;
      const o = specOf(node.class_type, name)?.[1] ?? {};
      const max = Math.min(Number(o.max ?? 2 ** 50), 2 ** 50);
      const min = Math.max(Number(o.min ?? 0), 0);
      changes.push({ node: id, input: name, value: min + Math.floor(Math.random() * (max - min)) });
    }
  }
  return changes;
}

// ---------------------------------------------------------------- LoRAs in a job
function outputsOf(cls) {
  const o = DEFS?.[cls]?.output;
  return Array.isArray(o) ? o.map((t) => (Array.isArray(t) ? "COMBO" : String(t))) : null;
}
const isDictLora = (v) => v && typeof v === "object" && !Array.isArray(v) && typeof v.lora === "string";
const isLoraNode = (node) => {
  const inp = node?.inputs || {};
  return "lora_name" in inp || Object.values(inp).some(isDictLora);
};

// [{name, strengths, off, node, op}]: op removes it.
function lorasIn(prompt) {
  const out = [];
  for (const id of Object.keys(prompt || {}).sort(cmpId)) {
    const node = prompt[id];
    const inp = node.inputs || {};
    if ("lora_name" in inp) {
      const sm = inp.strength_model, sc = inp.strength_clip;
      let strengths = isLink(sm) ? "(wired)" : fmt(sm ?? 1);
      if (sc !== undefined && !same(sc, sm)) strengths += ` / clip ${isLink(sc) ? "(wired)" : fmt(sc)}`;
      const passthrough = {};
      const outs = outputsOf(node.class_type) ?? (isLink(inp.clip) ? ["MODEL", "CLIP"] : ["MODEL"]);
      outs.forEach((t, i) => { if (isLink(inp[t.toLowerCase()])) passthrough[i] = t.toLowerCase(); });
      out.push({ node: id, name: isLink(inp.lora_name) ? "(wired)" : String(inp.lora_name), strengths,
        off: sm === 0 && (sc === undefined || sc === 0),
        op: { op: "remove_lora", node: id, passthrough } });
    }
    for (const [key, v] of Object.entries(inp)) {
      if (!isDictLora(v)) continue;
      let strengths = fmt(v.strength ?? 1);
      if (v.strengthTwo !== undefined && v.strengthTwo !== v.strength) strengths += ` / clip ${fmt(v.strengthTwo)}`;
      out.push({ node: id, key, name: v.lora, strengths, off: v.on === false,
        op: { op: "remove_lora", node: id, key, _value: v } });
    }
  }
  return out;
}

// Where a new LoRA loader can go: after the end of each LoRA chain, and after each model loader.
function addPoints(prompt) {
  const ids = Object.keys(prompt || {}).sort(cmpId);
  const modelSlot = (id) => outputsOf(prompt[id].class_type)?.indexOf("MODEL") ?? -1;
  const loras = ids.filter((id) => isLoraNode(prompt[id]) && modelSlot(id) >= 0);
  const feedsLora = (id) => loras.some((o) => o !== id && Object.values(prompt[o].inputs || {})
    .some((v) => isLink(v) && v[0] === id && v[1] === modelSlot(id)));
  const pts = [];
  for (const id of loras) if (!feedsLora(id)) pts.push({ id, kind: "after the LoRAs" });
  for (const id of ids) {
    if (loras.includes(id) || modelSlot(id) < 0 || isLink(prompt[id].inputs?.model)) continue;
    pts.push({ id, kind: "after the model loader" });
  }
  return pts.map((p) => ({ ...p, model_slot: modelSlot(p.id), clip_src: clipSourceFor(prompt, p.id),
    label: `${p.kind}: ${nodeTitle(p.id, prompt[p.id])} #${p.id}` }));
}

function clipSourceFor(prompt, id) {
  const c = (outputsOf(prompt[id].class_type) || []).indexOf("CLIP");
  if (c >= 0) return [id, c];
  // No CLIP output (UNET loader, model-only LoRA): use the one CLIP source the text encoders read.
  const seen = new Map();
  for (const n of Object.values(prompt)) {
    if (isLoraNode(n)) continue;
    const v = n.inputs?.clip;
    if (isLink(v)) seen.set(v.join(SEP), v);
  }
  return seen.size === 1 ? [...seen.values()][0].slice() : null;
}

// ---------------------------------------------------------------- styles
function injectStyle() {
  if (document.getElementById("qe-style")) return;
  const css = `
.qe-root{display:flex;flex-direction:column;gap:6px;height:100%;width:100%;box-sizing:border-box;padding:6px;
  font:12px sans-serif;color:var(--input-text,#ddd);overflow:hidden}
.qe-head{display:flex;align-items:center;gap:6px}
.qe-title{font-weight:600;font-size:13px;flex:1;min-width:0}
.qe-free{display:flex;align-items:center;gap:4px;font-size:11px;opacity:.85;cursor:pointer;white-space:nowrap}
.qe-msg{font-size:11px;color:var(--descrip-text,#aaa);white-space:pre-wrap}
.qe-msg.err,.qe-ferr{color:#f77}
.qe-list{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:4px;min-height:0}
.qe-empty{color:var(--descrip-text,#999);padding:8px 2px}
.qe-row{border:1px solid var(--border-color,#444);border-radius:6px;padding:4px 6px;background:var(--comfy-input-bg,#222)}
.qe-row.running{border-color:var(--p-primary-color,#4a8)}
.qe-row.open{border-color:#e9a23b}
.qe-line{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.qe-pos{font-weight:600;min-width:24px}
.qe-time{color:var(--descrip-text,#999);font-size:11px}
.qe-sum{flex:1 1 160px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.qe-snip{color:var(--descrip-text,#aaa);font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;margin-top:2px}
.qe-btns{display:flex;gap:2px;flex-wrap:wrap;margin-left:auto}
.qe-btn{background:var(--comfy-menu-bg,#333);color:inherit;border:1px solid var(--border-color,#555);border-radius:4px;
  padding:1px 6px;cursor:pointer;font:inherit;line-height:18px;white-space:nowrap}
.qe-btn:hover{filter:brightness(1.3)}
.qe-btn:disabled{opacity:.35;cursor:default;filter:none}
.qe-btn.on{border-color:var(--p-primary-color,#4a8);color:var(--p-primary-color,#6c9)}
.qe-bar{height:4px;background:var(--border-color,#444);border-radius:2px;margin-top:4px;overflow:hidden}
.qe-bar>div{height:100%;width:0;background:var(--p-primary-color,#4a8);transition:width .2s}
.qe-note{font-size:11px;color:#e9a23b;margin-top:2px;white-space:pre-wrap}
.qe-edit{margin-top:6px;border-top:1px solid var(--border-color,#444);padding-top:6px;display:flex;flex-direction:column;gap:6px}
.qe-tools{display:flex;gap:4px;align-items:center;flex-wrap:wrap}
.qe-input{background:var(--comfy-input-bg,#222);color:var(--input-text,#ddd);border:1px solid var(--border-color,#555);
  border-radius:4px;padding:2px 4px;font:inherit;box-sizing:border-box;min-width:0}
.qe-input:invalid{border-color:#f77}
textarea.qe-input{min-height:84px;resize:vertical;width:100%}
.qe-node{border-left:2px solid var(--border-color,#555);padding-left:6px}
.qe-node-h{font-weight:600;margin-bottom:2px}
.qe-node-h small{font-weight:normal;color:var(--descrip-text,#999);margin-left:4px}
.qe-field{display:grid;grid-template-columns:minmax(70px,28%) 1fr auto;gap:4px;align-items:start;margin:2px 0}
.qe-field>label{padding-top:3px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.qe-field.changed .qe-ctl .qe-input{border-color:#e9a23b;box-shadow:0 0 0 1px #e9a23b}
.qe-ferr{grid-column:1/-1;font-size:11px}
.qe-ctl{display:flex;min-width:0}
.qe-ctl>.qe-input:not([type=checkbox]){flex:1;width:100%}
.qe-sub{display:grid;grid-template-columns:auto 1fr;gap:2px 6px;align-items:center;flex:1;min-width:0}
.qe-ftools{display:flex;gap:2px}
.qe-pick{display:flex;justify-content:space-between;align-items:center;gap:6px;text-align:left;cursor:pointer;min-width:0}
.qe-grip{cursor:grab;touch-action:none;user-select:none;padding:0 2px;color:var(--descrip-text,#999);font-size:14px}
.qe-grip:active{cursor:grabbing}
.qe-row.dragging{opacity:.5}
.qe-drop{height:3px;border-radius:2px;background:var(--p-primary-color,#4a8);flex:none}
.qe-tabs{display:flex;gap:2px}
.qe-fav-name{font-weight:600}
.qe-star.on{color:#e9c23b;border-color:#e9c23b}
`;
  document.head.append(h("style", { id: "qe-style", textContent: css }));
}

// ---------------------------------------------------------------- searchable list
// A button that opens ComfyUI's own list menu, the one combo widgets (LoRA and model lists) use.
// The frontend adds its "Filter list" search box to that menu when it has more than 4 entries.
// items: [{value, text}]. Returns { el, set(value), get value }.
function listPicker(items, value, onPick, { title = "", style = {} } = {}) {
  let current = value;
  const label = h("span", { style: { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } });
  const b = h("button", { class: "qe-input qe-pick", type: "button", title: `${title}${title ? " " : ""}(type to search)`,
    style }, label, h("span", { textContent: "▾" }));
  const textOf = (v) => items.find((it) => same(it.value, v))?.text ?? String(v);
  const show = () => { label.textContent = textOf(current); b.title = `${textOf(current)}\n${title} (type to search)`; };
  show();
  b.onclick = (e) => {
    const LG = window.LiteGraph;
    if (!LG?.ContextMenu || !items.length) return;
    let event = e;
    if (!e.clientX && !e.clientY) { // opened from the keyboard: put the menu under the button
      const r = b.getBoundingClientRect();
      event = new MouseEvent("click", { clientX: r.left, clientY: r.bottom });
    }
    const inNode = b.closest(".qe-root")?.dataset.where === "node";
    const menu = new LG.ContextMenu(items.map((it) => it.text), {
      event,
      title: title || undefined,
      scale: inNode ? Math.max(1, app.canvas?.ds?.scale ?? 1) : 1,
      className: "dark",
      callback: (picked) => {
        const text = typeof picked === "string" ? picked : picked?.content;
        const it = items.find((x) => x.text === text);
        if (!it) return;
        current = it.value;
        show();
        onPick(it.value);
      },
    });
    // ComfyUI adds its filter box as the menu is made; if this frontend didn't, add one.
    if (menu?.root && !menu.root.querySelector(".comfy-context-menu-filter")) addFilterBox(menu);
  };
  return { el: b, set: (v) => { current = v; show(); }, get value() { return current; } };
}

function addFilterBox(menu) {
  const box = h("input", { class: "comfy-context-menu-filter", placeholder: "Filter list" });
  menu.root.prepend(box);
  const entries = [...menu.root.querySelectorAll(".litemenu-entry")];
  box.addEventListener("input", () => {
    const q = box.value.toLocaleLowerCase();
    for (const e of entries) e.style.display = !q || e.textContent.toLocaleLowerCase().includes(q) ? "" : "none";
  });
  box.addEventListener("keydown", (e) => {
    if (e.key === "Enter") entries.find((x) => x.style.display !== "none")?.click();
    else if (e.key === "Escape") menu.close?.();
    e.stopPropagation();
  });
  requestAnimationFrame(() => box.focus());
}

// ---------------------------------------------------------------- controls
// Each returns { el, set(value) } and calls onChange(value) when the user edits it.
function control(k, value, onChange, label) {
  if (k.kind === "combo") {
    const items = k.options.map((o) => ({ value: o, text: String(o) }));
    if (!items.some((it) => String(it.value) === String(value))) {
      items.unshift({ value, text: `${value}  (not installed)` });
    }
    const p = listPicker(items, value, onChange, { title: label, style: { flex: "1", width: "100%" } });
    return { el: p.el, set: p.set };
  }
  if (k.kind === "number") {
    const inp = h("input", { class: "qe-input", type: "number", step: "any", value: String(value ?? "") });
    if (k.o.min != null) inp.min = String(k.o.min);
    if (k.o.max != null) inp.max = String(k.o.max);
    inp.oninput = () => {
      if (inp.value === "") return;
      const n = Number(inp.value);
      if (Number.isFinite(n)) onChange(k.int ? Math.round(n) : n);
    };
    return { el: inp, set: (v) => { inp.value = String(v); } };
  }
  if (k.kind === "bool") {
    const cb = h("input", { class: "qe-input", type: "checkbox", checked: !!value });
    cb.onchange = () => onChange(cb.checked);
    return { el: cb, set: (v) => { cb.checked = !!v; } };
  }
  if (k.kind === "string") {
    const inp = h("input", { class: "qe-input", type: "text", value: String(value ?? "") });
    inp.oninput = () => onChange(inp.value);
    return { el: inp, set: (v) => { inp.value = String(v); } };
  }
  if (k.kind === "text") {
    const ta = h("textarea", { class: "qe-input", rows: 5, value: String(value ?? "") });
    ta.oninput = () => onChange(ta.value);
    return { el: ta, set: (v) => { ta.value = String(v); } };
  }
  if (k.kind === "dict") {
    let cur = clone(value) ?? {};
    const grid = h("div", { class: "qe-sub" });
    const build = () => {
      grid.replaceChildren();
      for (const [key, v] of Object.entries(cur)) {
        let sk;
        if (key === "lora" && typeof v === "string" && loraList()) sk = { kind: "combo", options: loraList(), o: {} };
        else if (v === null || typeof v === "object") sk = { kind: "json", o: {} };
        else sk = kindOf(null, v);
        if (sk.kind === "text") sk = { kind: "string", o: {} };
        const c = control(sk, v, (nv) => { cur = { ...cur, [key]: nv }; onChange(clone(cur)); }, key);
        grid.append(h("span", { textContent: key }), c.el);
      }
    };
    build();
    return { el: grid, set: (v) => { cur = clone(v) ?? {}; build(); } };
  }
  const ta = h("textarea", { class: "qe-input", rows: 3, value: JSON.stringify(value, null, 1) });
  ta.oninput = () => {
    try { const v = JSON.parse(ta.value); ta.setCustomValidity(""); onChange(v); }
    catch { ta.setCustomValidity("not valid JSON"); }
  };
  return { el: ta, set: (v) => { ta.value = JSON.stringify(v, null, 1); ta.setCustomValidity(""); } };
}

// ---------------------------------------------------------------- panel
export function buildPanel(root) {
  injectStyle();
  root.classList.add("qe-root");
  root.replaceChildren();

  const ui = {
    expanded: null,          // prompt_id whose editor is open
    drafts: new Map(),       // prompt_id -> Map(key -> {node, input, value})
    errors: new Map(),       // prompt_id -> {top, fields: Map(key -> message)}
    notes: new Map(),        // prompt_id -> message under the row
    rows: new Map(),         // prompt_id -> row record
    mode: "key",
    search: "",
    tab: "queue",            // queue | history | favorites
  };
  const title = h("div", { class: "qe-title", textContent: "Queue Editor" });
  const msg = h("div", { class: "qe-msg" });
  const list = h("div", { class: "qe-list" });
  const empty = h("div", { class: "qe-empty", textContent: "Nothing waiting. Queue some runs and they show up here." });
  // Server-side setting, shared by every panel: free memory before a job that loads another model.
  const freeBox = h("input", { type: "checkbox", disabled: true });
  const freeLbl = h("label", {
    class: "qe-free",
    title: "Before a job that loads a checkpoint, diffusion model or text encoder the previous job did not, "
      + "unload all models first. Stops \"VRAM reservation failed\" when jobs switch models; "
      + "costs a model reload on each switch. LoRA changes don't count.",
  }, freeBox, "Free memory on model change");
  getJSON("/queue_editor/settings").then((st) => {
    freeBox.checked = !!st.free_on_model_change;
    freeBox.disabled = !st.available;
    if (!st.available) freeLbl.title = "Not available: see the ComfyUI console for a Queue Editor error.";
  }).catch(() => { freeLbl.title = "Restart ComfyUI to use this (the server is running an older Queue Editor)."; });
  freeBox.addEventListener("change", async () => {
    const want = freeBox.checked;
    try {
      const st = await post("/queue_editor/settings", { free_on_model_change: want });
      freeBox.checked = !!st.free_on_model_change;
      say(want ? "Models will be unloaded before a job that switches model." : "Models stay loaded between jobs.");
    } catch (e) {
      freeBox.checked = !want;
      say(`Could not change the setting: ${e.message}`, true);
    }
  });
  const saved = h("div", { class: "qe-list", style: { display: "none" } });
  const tabBtns = {
    queue: btn("Queue", "Running and waiting jobs", () => showTab("queue")),
    history: btn("History", `The last ${20} different jobs that ran`, () => showTab("history")),
    favorites: btn("Favorites", "Jobs you starred in History", () => showTab("favorites")),
  };
  root.append(
    h("div", { class: "qe-head" }, title, freeLbl, btn("⟳", "Reload", () => {
      if (ui.tab === "queue") store.refresh(); else loadSaved();
    })),
    h("div", { class: "qe-tabs" }, Object.values(tabBtns)),
    msg, list, saved,
  );

  function showTab(tab) {
    ui.tab = tab;
    for (const [k, b] of Object.entries(tabBtns)) b.classList.toggle("on", k === tab);
    list.style.display = tab === "queue" ? "" : "none";
    saved.style.display = tab === "queue" ? "none" : "";
    freeLbl.style.display = tab === "queue" ? "" : "none";
    if (tab !== "queue") loadSaved();
  }

  // ---- History / Favorites
  let savedSeq = 0;
  async function loadSaved() {
    const kind = ui.tab;
    if (kind === "queue") return;
    const seq = ++savedSeq;
    let data;
    try {
      data = await getJSON(`${BASE}/history?kind=${kind}`);
    } catch (e) {
      if (seq !== savedSeq) return;
      saved.replaceChildren(h("div", { class: "qe-empty", textContent:
        `Could not read the ${kind}: ${e.message || e}. Restart ComfyUI if the Queue Editor was just updated.` }));
      return;
    }
    if (seq !== savedSeq || ui.tab !== kind) return;
    const favKeys = new Set(data.favorite_keys || []);
    const rows = (data.entries || []).map((e) => savedRow(kind, e, favKeys.has(e.key)));
    saved.replaceChildren(...(rows.length ? rows : [h("div", { class: "qe-empty", textContent: kind === "history"
      ? "No history yet. Jobs show up here when they start running."
      : "No favorites yet. Click ★ on a History entry to keep it here." })]));
  }

  function savedRow(kind, e, isFav) {
    const sum = summarize(e.prompt);
    const when = e.time ? new Date(e.time) : null;
    const whenText = when ? `${when.toLocaleDateString()} ${when.toLocaleTimeString()}` : "";
    const full = async () => getJSON(`${BASE}/history/item?kind=${kind}&id=${encodeURIComponent(e.id)}`);
    const ckpt = sum.line.split(" · ")[0];
    const loadName = e.name || `${ckpt && ckpt !== "(no settings found)" ? ckpt : "workflow"} ${when
      ? when.toLocaleTimeString().replace(/:/g, ".") : ""}`.trim();
    const buttons = [
      btn("Load", "Open this workflow in a new canvas tab", async () => {
        try {
          const entry = await full();
          const wf = entry.extra_pnginfo?.workflow;
          if (wf) await app.loadGraphData(clone(wf), true, true, loadName);
          else await app.loadApiJson(clone(entry.prompt), loadName);
          say(`Loaded ${loadName}.`);
        } catch (err) {
          say(`Could not load it: ${err.message || err}`, true);
        }
      }),
      btn("Queue", "Run this again exactly as it was", async () => {
        try {
          const entry = await full();
          const body = { prompt: entry.prompt, client_id: api.clientId };
          if (entry.extra_pnginfo) body.extra_data = { extra_pnginfo: entry.extra_pnginfo };
          await post("/prompt", body);
          say("Queued.");
          store.refresh();
        } catch (err) {
          say(`Not queued: ${err.message || err}`, true, 15000);
        }
      }),
    ];
    if (kind === "history") {
      buttons.push(
        btn("★", isFav ? "Already in Favorites" : "Add to Favorites", async () => {
          if (isFav) { say("That one is already in Favorites."); return; }
          try {
            const res = await post(`${BASE}/favorites`, { action: "add", history_id: e.id });
            if (res?.error) say(res.error, true); else say("Added to Favorites.");
          } catch (err) { say(String(err.message || err), true); }
          loadSaved();
        }, { className: `qe-btn qe-star${isFav ? " on" : ""}` }),
        btn("✕", "Remove from History", async () => {
          try { await post(`${BASE}/history/remove`, { id: e.id }); }
          catch (err) { say(String(err.message || err), true); }
          loadSaved();
        }));
    } else {
      buttons.push(
        btn("Rename", "Give this favorite a name (empty = the automatic summary)", async () => {
          const name = window.prompt("Name for this favorite (leave empty for none):", e.name || "");
          if (name === null) return;
          try {
            const res = await post(`${BASE}/favorites`, { action: "rename", id: e.id, name });
            if (res?.error) say(res.error, true);
          } catch (err) { say(String(err.message || err), true); }
          loadSaved();
        }),
        btn("✕", "Remove from Favorites", async () => {
          if (!confirm(`Remove ${e.name ? `"${e.name}"` : "this favorite"} from Favorites?`)) return;
          try { await post(`${BASE}/favorites`, { action: "remove", id: e.id }); }
          catch (err) { say(String(err.message || err), true); }
          loadSaved();
        }));
    }
    return h("div", { class: "qe-row" },
      e.name ? h("div", { class: "qe-fav-name", textContent: e.name }) : null,
      h("div", { class: "qe-line" },
        h("span", { class: "qe-time", textContent: whenText }),
        h("span", { class: "qe-sum", textContent: sum.line, title: [sum.line, ...sum.loras].join("\n") }),
        h("span", { class: "qe-btns" }, buttons)),
      sum.text ? h("div", { class: "qe-snip", textContent: sum.text, title: sum.text }) : null);
  }

  const onJobStart = () => { if (ui.tab === "history") setTimeout(loadSaved, 300); };
  historyListeners.add(onJobStart);
  showTab("queue");

  let msgTimer = null;
  function say(text, err = false, ms = 8000) {
    clearTimeout(msgTimer);
    msg.textContent = text || "";
    msg.classList.toggle("err", !!err);
    if (text && ms) msgTimer = setTimeout(() => { msg.textContent = ""; }, ms);
  }
  const draftOf = (pid) => {
    if (!ui.drafts.has(pid)) ui.drafts.set(pid, new Map());
    return ui.drafts.get(pid);
  };
  const hasDraft = (pid) => (ui.drafts.get(pid)?.size ?? 0) > 0;
  const editing = (r) => {
    const a = document.activeElement;
    return hasDraft(r.job.prompt_id) || (r.el.contains(a) && /^(INPUT|TEXTAREA|SELECT)$/.test(a?.tagName));
  };

  async function act(fn, okText) {
    try {
      const res = await fn();
      if (res?.error) say(res.error, true);
      else if (okText) say(okText);
    } catch (e) {
      say(String(e.message || e), true);
    }
    store.refresh();
  }

  // ---- one row
  function makeRow(job) {
    const pid = job.prompt_id;
    const running = job.status === "running";
    const sum = summarize(job.prompt);
    const r = { job, sig: job.sig };
    r.pos = h("span", { class: "qe-pos" });
    const time = job.create_time ? new Date(job.create_time).toLocaleTimeString() : "";
    r.front = btn("⤒", "Move to the front (runs next)", () => act(() => post(`${BASE}/move`, { prompt_id: pid, to: "front" })));
    const dup = btn("⧉", "Duplicate: add a copy right after this job", () =>
      act(() => post(`${BASE}/duplicate`, { prompt_id: pid }), "Duplicated."));
    const dupSeed = btn("⧉🎲", "Duplicate with a new random seed", () => act(async () => {
      await loadDefs();
      const changes = newSeedChanges(r.job.prompt);
      const { workflow } = await workflowFor(pid, changes);
      return post(`${BASE}/duplicate`, { prompt_id: pid, changes, workflow });
    }, "Duplicated with a new seed."));
    const buttons = running
      ? [dup, dupSeed, btn("Cancel", "Stop this run", () =>
          act(() => post("/interrupt", { prompt_id: pid }), "Cancelling…"))]
      : [r.front, dup, dupSeed,
         btn("✕", "Delete this job", () => act(() => post("/queue", { delete: [pid] }), "Deleted.")),
         btn(ui.expanded === pid ? "Close" : "Edit", "Edit this job's settings", () => {
           if (ui.expanded === pid && hasDraft(pid) && !confirm("Close and drop your unsaved changes?")) return;
           if (ui.expanded === pid) { ui.drafts.delete(pid); ui.errors.delete(pid); }
           const prev = ui.expanded;
           ui.expanded = ui.expanded === pid ? null : pid;
           if (prev && prev !== pid && ui.rows.has(prev)) {
             ui.drafts.delete(prev); ui.errors.delete(prev); rebuild(ui.rows.get(prev));
           }
           rebuild(r);
         }, ui.expanded === pid ? { className: "qe-btn on" } : {})];

    r.el = h("div", { class: `qe-row${running ? " running" : ""}${ui.expanded === pid ? " open" : ""}` },
      h("div", { class: "qe-line" },
        running ? null : h("span", { class: "qe-grip", textContent: "⠿", title: "Drag to move this job",
          onpointerdown: (e) => startDrag(e, r) }),
        r.pos,
        h("span", { class: "qe-time", textContent: time }),
        h("span", { class: "qe-sum", textContent: sum.line, title: [sum.line, ...sum.loras].join("\n") }),
        h("span", { class: "qe-btns" }, buttons)),
      sum.text ? h("div", { class: "qe-snip", textContent: sum.text, title: sum.text }) : null);
    if (running) {
      r.bar = h("div");
      r.el.append(h("div", { class: "qe-bar" }, r.bar));
      const p = store.progress.get(pid);
      if (p) r.bar.style.width = `${Math.round((100 * p.value) / Math.max(1, p.max))}%`;
    }
    r.note = h("div", { class: "qe-note", textContent: ui.notes.get(pid) ?? "" });
    ui.notes.delete(pid); // shown once
    r.el.append(r.note);
    if (!running && ui.expanded === pid) r.el.append(buildEditor(r));
    return r;
  }

  function rebuild(r) {
    const job = store.data.pending.find((j) => j.prompt_id === r.job.prompt_id)
      ?? store.data.running.find((j) => j.prompt_id === r.job.prompt_id) ?? r.job;
    const nr = makeRow(job);
    r.el.replaceWith(nr.el);
    ui.rows.set(job.prompt_id, nr);
    placeRows();
    return nr;
  }

  function setNote(r, text) {
    if (text) ui.notes.set(r.job.prompt_id, text); else ui.notes.delete(r.job.prompt_id);
    r.note.textContent = text || "";
  }

  // ---- editor
  function buildEditor(r) {
    const pid = r.job.prompt_id;
    const draft = draftOf(pid);
    const errs = ui.errors.get(pid);
    const box = h("div", { class: "qe-edit" });
    const save = btn("Save", "Write these changes into the waiting job", () => saveJob(r));
    const revert = btn("Revert", "Drop your changes and show the job as it is now", () => {
      ui.drafts.delete(pid); ui.errors.delete(pid); setNote(r, ""); rebuild(r);
    });
    const keyB = btn("Key fields", "Seeds, steps, cfg, sampler, prompts, models, LoRAs, size", () => {
      ui.mode = "key"; fill();
    });
    const allB = btn("All fields", "Every setting in the job", () => { ui.mode = "all"; fill(); });
    const search = h("input", { class: "qe-input", type: "search", placeholder: "Filter: node or field name",
      value: ui.search, style: { flex: "1 1 120px" } });
    search.oninput = () => { ui.search = search.value; fill(); };
    const top = h("div", { class: "qe-msg err", textContent: errs?.top ?? "" });
    const body = h("div", { style: { display: "flex", flexDirection: "column", gap: "6px" } });
    r.updateButtons = () => { save.disabled = !draft.size; };
    r.updateButtons();
    const loraSlot = h("div");
    loraSlot.append(buildLoraBox(r));
    box.append(h("div", { class: "qe-tools" }, keyB, allB, search, save, revert), top, loraSlot, body);

    function fill() {
      keyB.classList.toggle("on", ui.mode === "key");
      allB.classList.toggle("on", ui.mode === "all");
      const prompt = r.job.prompt || {};
      const q = ui.search.trim().toLowerCase();
      const groups = [];
      for (const id of Object.keys(prompt).sort(cmpId)) {
        const node = prompt[id];
        const name = nodeTitle(id, node);
        const nodeHit = !q || name.toLowerCase().includes(q) || String(node.class_type).toLowerCase().includes(q);
        const fields = [];
        for (const [input, value] of Object.entries(node.inputs || {})) {
          if (isLink(value)) continue;
          const k = kindOf(specOf(node.class_type, input), value);
          const key = KEY_RE.test(input) || k.kind === "text"
            || (k.kind === "dict" && typeof value?.lora === "string");
          if (ui.mode === "key" && !key && !draft.has(id + SEP + input)) continue;
          if (q && !nodeHit && !input.toLowerCase().includes(q)) continue;
          fields.push(buildField(r, id, node, input, value, k));
        }
        if (fields.length) {
          groups.push(h("div", { class: "qe-node" },
            h("div", { class: "qe-node-h" }, name,
              h("small", { textContent: `${name === node.class_type ? "" : node.class_type + " "}#${id}` })),
            fields));
        }
      }
      body.replaceChildren(...(groups.length ? groups
        : [h("div", { class: "qe-empty", textContent: q ? "No fields match the filter."
          : "No settings to show here. Try All fields." })]));
    }
    fill();
    if (!DEFS) {
      loadDefs().then(() => {
        if (!box.isConnected) return;
        loraSlot.replaceChildren(buildLoraBox(r));
        if (!draft.size) fill();
      });
    }
    return box;
  }

  function buildLoraBox(r) {
    const prompt = r.job.prompt || {};
    const box = h("div", { class: "qe-node" }, h("div", { class: "qe-node-h" }, "LoRAs"));
    const loras = lorasIn(prompt);
    if (!loras.length) box.append(h("div", { class: "qe-snip", textContent: "No LoRAs in this job." }));
    for (const L of loras) {
      const where = `${nodeTitle(L.node, prompt[L.node])} #${L.node}${L.key ? ` · ${L.key}` : ""}`;
      box.append(h("div", { class: "qe-line" },
        h("span", { class: "qe-sum", textContent: `${stem(L.name)}  ${L.strengths}${L.off ? "  (off)" : ""}`,
          title: `${L.name}\n${where}` }),
        btn("✕", L.key ? `Remove ${stem(L.name)} from ${where}`
          : `Remove ${stem(L.name)}: its loader is taken out and model/clip are wired straight past it`,
        () => saveJob(r, [L.op], `Removed ${stem(L.name)} (done; no Save needed).`))));
    }
    if (!DEFS) { box.append(h("div", { class: "qe-snip", textContent: "Loading the LoRA list…" })); return box; }
    const names = loraList() || [];
    const pts = addPoints(prompt);
    if (!names.length || !pts.length) {
      box.append(h("div", { class: "qe-snip", textContent: !names.length ? "No LoRA files found."
        : "Can't add a LoRA: no model loader found in this job." }));
      return box;
    }
    const pick = listPicker(names.map((n) => ({ value: n, text: String(n) })), names[0], () => {},
      { title: "LoRA to add", style: { flex: "1 1 160px" } });
    const num = (title) => h("input", { class: "qe-input", type: "number", step: "any", value: "1",
      title, style: { width: "64px" } });
    const sm = num("Model strength"), sc = num("Clip strength");
    const syncClip = () => {
      const noClip = !pts[at.value]?.clip_src;
      sc.disabled = noClip;
      sc.title = noClip ? "No CLIP here: the LoRA is added to the model only" : "Clip strength";
    };
    const at = listPicker(pts.map((p, i) => ({ value: i, text: p.label })), 0, syncClip,
      { title: "Where the new loader goes", style: { flex: "1 1 160px" } });
    syncClip();
    const add = btn("Add", "Add this LoRA to the job", () => {
      const p = pts[at.value];
      const m = Number(sm.value), c = Number(sc.value);
      if (!Number.isFinite(m) || (!sc.disabled && !Number.isFinite(c))) { say("Strength must be a number.", true); return; }
      saveJob(r, [{ op: "add_lora", after: p.id, model_slot: p.model_slot, clip_src: p.clip_src,
        lora_name: pick.value, strength_model: m, strength_clip: sc.disabled ? m : c }],
      `Added ${stem(pick.value)} (done; no Save needed).`);
    });
    box.append(
      h("div", { class: "qe-tools", style: { marginTop: "4px" } }, h("span", { textContent: "Add" }), pick.el,
        h("span", { textContent: "model" }), sm, h("span", { textContent: "clip" }), sc),
      h("div", { class: "qe-tools", style: { marginTop: "2px" } }, at.el, add));
    return box;
  }

  function buildField(r, id, node, input, orig, k) {
    const pid = r.job.prompt_id;
    const draft = draftOf(pid);
    const key = id + SEP + input;
    const cur = draft.has(key) ? draft.get(key).value : orig;
    const wrap = h("div", { class: `qe-field${draft.has(key) ? " changed" : ""}` });
    const setValue = (v) => {
      if (same(v, orig)) draft.delete(key);
      else draft.set(key, { node: id, input, value: v });
      wrap.classList.toggle("changed", draft.has(key));
      r.updateButtons?.();
    };
    const c = control(k, cur, setValue, input);
    const tools = h("span", { class: "qe-ftools" });
    if (SEED_RE.test(input) && k.kind === "number") {
      tools.append(btn("🎲", "New random seed", () => {
        const max = Math.min(Number(k.o.max ?? 2 ** 50), 2 ** 50);
        const v = Math.floor(Math.random() * max);
        c.set(v); setValue(v);
      }));
    }
    tools.append(btn("→ all", "Set this value on every other waiting job", () =>
      applyAll(r, id, node, input, draft.has(key) ? draft.get(key).value : orig)));
    wrap.append(h("label", { textContent: input, title: input }), h("div", { class: "qe-ctl" }, c.el), tools);
    const err = ui.errors.get(pid)?.fields?.get(key);
    if (err) wrap.append(h("div", { class: "qe-ferr", textContent: err }));
    return wrap;
  }

  function readErrors(res) {
    const fields = new Map();
    const loose = [];
    for (const [nid, ne] of Object.entries(res.node_errors || {})) {
      for (const e of ne?.errors || []) {
        const text = [e.message, e.details].filter(Boolean).join(": ");
        const input = e.extra_info?.input_name;
        if (input) fields.set(nid + SEP + input, text);
        else loose.push(`${ne.class_type ?? "#" + nid}: ${text}`);
      }
    }
    const top = [res.error, ...loose].filter(Boolean).join("\n");
    return { top, fields };
  }

  // Saves the unsaved field changes, plus ops (LoRA add/remove) when given.
  async function saveJob(r, ops = [], doneText = "Saved.") {
    const pid = r.job.prompt_id;
    const changes = [...draftOf(pid).values()];
    if (!changes.length && !ops.length) return;
    say("Saving…", false, 0);
    await loadDefs();
    const { workflow, missed } = await workflowFor(pid, changes, ops, r.job.prompt, r.job.has_workflow);
    let res;
    try {
      res = (await post(`${BASE}/edit`, { jobs: [{ prompt_id: pid, changes, ops, workflow }] })).results?.[0];
    } catch (e) {
      say(String(e.message || e), true);
      return;
    }
    if (res?.result === "ok" && ops.length && res.ops_applied !== ops.length) {
      // An older Queue Editor server answers ok but ignores LoRA add/remove.
      say("The LoRA change was not made: ComfyUI is still running an older Queue Editor. "
        + "Restart ComfyUI, reload this page, and try again.", true, 0);
      if (changes.length) ui.drafts.delete(pid); // the field changes did go through
      store.refresh();
      return;
    }
    if (res?.result === "ok") {
      ui.drafts.delete(pid);
      ui.errors.delete(pid);
      ui.notes.set(pid, missed.length
        ? `${doneText} The workflow stored in the image could not be updated for: ${missed.join(", ")} (the run itself uses the new values).`
        : doneText);
      document.activeElement?.blur?.();
      say("");
      await store.refresh();
    } else if (res?.result === "invalid") {
      ui.errors.set(pid, readErrors(res));
      say("Not saved: ComfyUI rejected a value. See the red notes.", true);
      rebuild(r);
    } else {
      say(res?.error ?? "Not saved.", true);
      store.refresh();
    }
  }

  async function applyAll(r, id, node, input, value) {
    const cls = node.class_type;
    const others = store.data.pending.filter((j) => j.prompt_id !== r.job.prompt_id);
    if (!others.length) { say("There are no other waiting jobs."); return; }
    if (!confirm(`Set ${nodeTitle(id, node)} → ${input} = ${short(value)}\non the other ${others.length} waiting job(s)?`)) return;
    say("Applying…", false, 0);
    let wfs = new Map();
    try {
      const full = await getJSON(`${BASE}/list?workflows=1`);
      wfs = new Map(full.pending.map((j) => [j.prompt_id, j.workflow]));
    } catch { /* jobs still change; only the image workflows are left as they were */ }
    await loadDefs();
    const jobs = [];
    const skipped = new Map();
    const skip = (why) => skipped.set(why, (skipped.get(why) ?? 0) + 1);
    let unchanged = 0;
    for (const o of others) {
      let target = o.prompt?.[id]?.class_type === cls ? id : null;
      if (!target) {
        const found = Object.entries(o.prompt || {}).filter(([, n]) => n.class_type === cls);
        if (found.length !== 1) { skip(found.length ? `several ${cls} nodes` : `no ${cls}`); continue; }
        target = found[0][0];
      }
      const curVal = o.prompt[target].inputs?.[input];
      if (isLink(curVal)) { skip(`${input} is wired from another node`); continue; }
      if (same(curVal, value)) { unchanged++; continue; }
      const changes = [{ node: target, input, value }];
      const { workflow } = patchWorkflow(wfs.get(o.prompt_id), changes);
      jobs.push({ prompt_id: o.prompt_id, changes, workflow });
    }
    let results = [];
    if (jobs.length) {
      try {
        results = (await post(`${BASE}/edit`, { jobs })).results || [];
      } catch (e) {
        say(String(e.message || e), true);
        return;
      }
    }
    const ok = results.filter((x) => x.result === "ok").length;
    for (const x of results) {
      if (x.result === "started") skip("already started");
      else if (x.result !== "ok") skip(`rejected (${short(readErrors(x).top || x.result, 60)})`);
    }
    const parts = [`Set on ${ok} of ${others.length} other job(s).`];
    if (unchanged) parts.push(`${unchanged} already had that value.`);
    if (skipped.size) parts.push("Skipped: " + [...skipped].map(([why, n]) => `${n} ${why}`).join("; ") + ".");
    say(parts.join(" "), skipped.size > 0, 15000);
    store.refresh();
  }

  // ---- list
  // ---- drag to reorder (pointer events: the browser's own drag-and-drop would reach
  // ComfyUI's page-wide drop handler, which loads dropped workflows)
  function startDrag(e, r) {
    if (e.button !== 0 || r.job.status !== "pending") return;
    e.preventDefault();
    e.stopPropagation();
    const grip = e.currentTarget;
    const order = store.data.pending.map((j) => j.prompt_id);
    const from = order.indexOf(r.job.prompt_id);
    if (from < 0) return;
    const els = order.map((pid) => ui.rows.get(pid)?.el).filter(Boolean);
    const line = h("div", { class: "qe-drop" });
    let to = from;
    let scrollTimer = null;
    ui.dragging = true;
    r.el.classList.add("dragging");
    grip.setPointerCapture?.(e.pointerId);

    const move = (ev) => {
      let idx = els.length;
      for (let i = 0; i < els.length; i++) {
        const b = els[i].getBoundingClientRect();
        if (ev.clientY < b.top + b.height / 2) { idx = i; break; }
      }
      to = idx > from ? idx - 1 : idx;
      if (idx < els.length) els[idx].before(line); else els[els.length - 1].after(line);
      line.style.display = to === from ? "none" : "";
      // Scroll the list when dragging near its top or bottom edge.
      const lb = list.getBoundingClientRect();
      const edge = Math.max(24, lb.height * 0.1);
      const dy = ev.clientY < lb.top + edge ? -12 : ev.clientY > lb.bottom - edge ? 12 : 0;
      clearInterval(scrollTimer);
      if (dy) scrollTimer = setInterval(() => { list.scrollTop += dy; }, 30);
    };
    const end = (ev) => {
      grip.removeEventListener("pointermove", move);
      grip.removeEventListener("pointerup", end);
      grip.removeEventListener("pointercancel", end);
      clearInterval(scrollTimer);
      line.remove();
      r.el.classList.remove("dragging");
      ui.dragging = false;
      const pid = r.job.prompt_id;
      if (ev.type === "pointerup" && to !== from) {
        // Show the new order right away; the server's answer then confirms it.
        const p = store.data.pending;
        p.splice(to, 0, ...p.splice(from, 1));
        render();
        act(() => post(`${BASE}/move`, { prompt_id: pid, to }));
      } else if (ui.renderWaiting) {
        render();
      }
    };
    grip.addEventListener("pointermove", move);
    grip.addEventListener("pointerup", end);
    grip.addEventListener("pointercancel", end);
  }

  // Order the rows and label them. Every redraw ends here, including one row being rebuilt
  // (Edit, Revert), so a fresh row always gets its number and arrow states.
  function placeRows() {
    const { running, pending } = store.data;
    pending.forEach((job, i) => {
      const r = ui.rows.get(job.prompt_id);
      if (!r) return;
      r.pos.textContent = `#${i + 1}`;
      r.front.disabled = i === 0;
    });
    for (const job of running) {
      const r = ui.rows.get(job.prompt_id);
      if (r) r.pos.textContent = "▶";
    }
    const want = [...store.data.running, ...store.data.pending]
      .map((j) => ui.rows.get(j.prompt_id)?.el).filter(Boolean);
    const have = [...list.children].filter((c) => c.classList.contains("qe-row"));
    if (have.length !== want.length || have.some((c, i) => c !== want[i])) list.append(...want);
    empty.remove();
    if (!want.length) list.append(empty);
  }

  function render() {
    if (ui.dragging) { ui.renderWaiting = true; return; }
    ui.renderWaiting = false;
    const { running, pending } = store.data;
    title.textContent = `Queue Editor: ${running.length ? "1 running, " : ""}${pending.length} waiting`;
    if (store.error) say(store.error, true, 0);
    else if (msg.classList.contains("err") && msg.textContent.startsWith("Could not read the queue")) say("");

    const seen = new Set();
    for (const job of [...running, ...pending]) {
      const pid = job.prompt_id;
      seen.add(pid);
      let r = ui.rows.get(pid);
      if (!r) {
        r = makeRow(job);
        ui.rows.set(pid, r);
      } else if (r.sig !== job.sig) {
        if (job.status === "running" && hasDraft(pid)) {
          say(`A job started before your edits to it were saved; those edits were dropped.`, true);
          ui.drafts.delete(pid); ui.errors.delete(pid);
          if (ui.expanded === pid) ui.expanded = null;
        }
        if (job.status === "pending" && editing(r)) {
          r.job = job;
          r.sig = job.sig;
          setNote(r, "This job was changed somewhere else while you were editing it. Save writes your changes "
            + "onto the new version; Revert shows the new version.");
        } else {
          r.job = job;
          r = rebuild(r);
        }
      } else {
        r.job = job;
      }
    }
    for (const [pid, r] of ui.rows) {
      if (seen.has(pid)) continue;
      r.el.remove();
      ui.rows.delete(pid);
      ui.drafts.delete(pid); ui.errors.delete(pid); ui.notes.delete(pid);
      if (ui.expanded === pid) ui.expanded = null;
    }
    placeRows();
  }

  function onProgress(p) {
    const r = ui.rows.get(p.prompt_id);
    if (r?.bar) r.bar.style.width = `${Math.round((100 * p.value) / Math.max(1, p.max))}%`;
  }

  loadDefs();
  const unsub = store.subscribe(render);
  const unprog = store.onProgress(onProgress);
  return {
    destroy() { unsub(); unprog(); historyListeners.delete(onJobStart); clearTimeout(msgTimer); },
    refresh: () => store.refresh(),
  };
}

// ---------------------------------------------------------------- registration
app.registerExtension({
  name: "Nine-Iron.QueueEditor",

  registerCustomNodes() {
    const LG = window.LiteGraph;
    const Base = LG?.LGraphNode ?? window.LGraphNode;
    if (!Base) return;
    class QueueEditorNode extends Base {
      constructor(title) {
        super(title ?? "Queue Editor");
        this.isVirtualNode = true;
        this.serialize_widgets = false;
        this.properties = this.properties ?? {};
      }
      ensurePanel() {
        if (!this.__root) {
          this.__root = h("div");
          this.__root.dataset.where = "node"; // list menus scale with the canvas zoom
          // Keep canvas shortcuts and zoom out of the panel.
          this.__root.addEventListener("keydown", (e) => e.stopPropagation());
          this.__root.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });
          this.addDOMWidget?.("queue", "queue_editor_panel", this.__root, {
            serialize: false, hideOnZoom: false, getMinHeight: () => 220,
          });
          this.setSize?.([520, 640]);
        }
        this.__qe ??= buildPanel(this.__root);
      }
      onNodeCreated() { this.ensurePanel(); }
      onAdded() { this.ensurePanel(); }
      onRemoved() {
        this.__qe?.destroy();
        this.__qe = null;
      }
    }
    QueueEditorNode.title = "Queue Editor";
    QueueEditorNode.category = "utils";
    QueueEditorNode.description = "Shows the running job and every waiting job. Edit a waiting job's settings, "
      + "reorder, duplicate or delete jobs, or set one value on all of them. Never part of a run.";
    LG.registerNodeType("QueueEditor", QueueEditorNode);
  },

  setup() {
    let panel = null;
    app.extensionManager?.registerSidebarTab?.({
      id: "queue-editor",
      icon: "pi pi-sliders-h",
      title: "Queue Editor",
      tooltip: "Queue Editor: change waiting jobs",
      type: "custom",
      render: (el) => {
        panel?.destroy();
        const root = h("div");
        el.replaceChildren(root);
        el.style.height = "100%";
        panel = buildPanel(root);
      },
      destroy: () => { panel?.destroy(); panel = null; },
    });
  },
});
