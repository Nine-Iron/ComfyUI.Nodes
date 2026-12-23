// Sampler Sweep: sets the KSampler's sampler / scheduler / steps / cfg right
// before each queued run. ComfyUI calls beforeQueued() on every widget before
// it builds each prompt of a batch, so run N of "Run x N" gets combination N.
// Within the node, cfg changes fastest, then steps, scheduler, sampler.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Shared sweep engine. Sampler Sweep, LoRA Strength Sweep and Checkpoint Sweep
// each ship a copy; whichever loads first creates it and the others register
// into it, so all sweep nodes in a workflow share one counter (a full grid of
// runs). Keep the copies identical and bump ENGINE_VERSION in all of them.
const ENGINE_VERSION = 11;

function createEngine(app, previous) {
  previous?.stop?.(); // an older engine's graph watcher
  const KINDS = { ...(previous?.KINDS ?? {}) };
  const MAX_VALUES = 1000;
  const FOLLOW = "same as model";

  const widget = (node, name) => node.widgets?.find((w) => w.name === name);
  const decimals = (s) => (s.includes(".") ? s.length - s.indexOf(".") - 1 : 0);
  const classOf = (n) => n.comfyClass ?? n.type;
  const kindOf = (n) => KINDS[classOf(n)];
  const graphNodes = (g) => g?.nodes ?? g?._nodes ?? [];

  // "20,30,40" / "20-40:5" / "0.4-1:0.2" / "0-1:.25" / "-1..1:0.5" -> numbers,
  // in order, at the precision written (no rounding beyond that).
  const NUM = String.raw`(?:\d+(?:\.\d*)?|\.\d+)`;
  const RANGE = new RegExp(String.raw`^(-?${NUM})\s*(?:\.\.|to|-)\s*(-?${NUM})(?:\s*:\s*(${NUM}))?$`, "i");
  function expandNumbers(spec, kind) {
    const out = [], errors = [];
    let tooMany = 0;
    for (const raw of String(spec).split(",")) {
      const part = raw.trim();
      if (!part) continue;
      const m = part.match(RANGE);
      if (m) {
        const step = m[3] ?? (kind === "int" ? "1" : "0.5");
        const d = Math.max(decimals(m[1]), decimals(m[2]), decimals(step));
        const scale = 10 ** d;
        const a = Math.round(parseFloat(m[1]) * scale), b = Math.round(parseFloat(m[2]) * scale);
        const s = Math.round(parseFloat(step) * scale);
        if (s <= 0) { errors.push(`step 0 in "${part}"`); continue; }
        const count = Math.floor(Math.abs(b - a) / s) + 1;
        if (out.length + count > MAX_VALUES) { tooMany += count; continue; }
        for (let k = 0, dir = a <= b ? 1 : -1; k < count; k++) out.push(Number(((a + dir * k * s) / scale).toFixed(d)));
      } else if (/^-?(?:\d+(?:\.\d*)?|\.\d+)$/.test(part)) {
        out.push(Number(part));
      } else {
        errors.push(`"${part}" is not a number or range`);
      }
    }
    if (tooMany) errors.push(`${tooMany} values is too many (the most is ${MAX_VALUES}): use a bigger step`);
    let vals = kind === "int" ? out.map((v) => Math.round(v)).filter((v) => v >= 1) : out;
    vals = [...new Set(vals)];
    return { values: vals, errors };
  }

  // "euler, dpmpp_*" -> option names; "*" or empty -> all of them.
  function expandCombo(spec, options) {
    const s = String(spec).trim();
    if (!s || s === "*") return { values: [...options], errors: [] };
    const out = [], errors = [];
    for (const raw of s.split(",")) {
      const part = raw.trim();
      if (!part) continue;
      if (part.includes("*")) {
        const re = new RegExp("^" + part.split("*").map((x) => x.replace(/[.+?^${}()|[\]\\]/g, "\\$&")).join(".*") + "$", "i");
        const hits = options.filter((o) => re.test(o));
        if (hits.length) out.push(...hits);
        else errors.push(`nothing matches "${part}"`);
      } else {
        const hit = options.find((o) => o.toLowerCase() === part.toLowerCase());
        if (hit) out.push(hit);
        else errors.push(`unknown "${part}"`);
      }
    }
    return { values: [...new Set(out)], errors };
  }

  function comboOptions(w) {
    const v = w?.options?.values;
    return typeof v === "function" ? v() : Array.isArray(v) ? v : [];
  }

  // The node feeding input slot `i`, looking through old-style Reroute nodes.
  function upstream(node, i) {
    const graph = node.graph ?? app.graph;
    let n = node, slot = i;
    for (let hops = 0; hops < 50; hops++) {
      const id = n.inputs?.[slot]?.link;
      if (id == null) return null;
      const link = graph.links?.get?.(id) ?? graph.links?.[id];
      const from = link && graph.getNodeById(link.origin_id);
      if (!from) return null;
      if (classOf(from) !== "Reroute") return from;
      n = from; slot = 0;
    }
    return null;
  }

  const isConnected = (node) => (node.inputs ?? []).some((inp) => inp.link != null && !inp.widget);

  // The nodes a sweep node drives: the ones wired into its inputs, or, with
  // nothing wired in, every node in the workflow that has its kind's widgets.
  function targets(node) {
    const names = kindOf(node).params.map((p) => p.target);
    // Muted (2) or bypassed (4) nodes don't run: leave them out.
    const fits = (n) => n && !kindOf(n) && n.mode !== 2 && n.mode !== 4 && names.some((name) => widget(n, name));
    if (isConnected(node)) {
      const found = [];
      (node.inputs ?? []).forEach((inp, i) => {
        if (inp.widget) return;
        const n = upstream(node, i);
        if (fits(n) && !found.includes(n)) found.push(n);
      });
      return found;
    }
    return graphNodes(node.graph ?? app.graph).filter(fits);
  }

  const nameOf = (n) => `${n.title || classOf(n)} #${n.id}`;

  const keyOf = (p) => p.key ?? p.target;

  // Helpers a kind with its own plan()/apply()/describe() can use.
  const H = { widget, classOf, kindOf, graphNodes, expandNumbers, expandCombo, comboOptions, targets, upstream, isConnected,
    nameOf: (n) => nameOf(n), FOLLOW };

  // One node's settings: the value list of every parameter that is not off.
  // A kind may build its own (dynamic) parameter list with plan(node, H), and a
  // combo parameter may pick its own values with select(node, options, H).
  function buildPlan(node) {
    const kind = kindOf(node);
    if (kind.plan) {
      const r = kind.plan(node, H);
      const pl = { tgs: [], params: [], errors: [], warnings: [], ...r, node, kind };
      pl.ok ??= pl.tgs.length > 0 && pl.errors.length === 0 && pl.params.length > 0;
      return pl;
    }
    const tgs = targets(node);
    const params = [], errors = [], absent = [];
    for (const p of kind.params) {
      const mode = widget(node, p.mode)?.value ?? "off";
      if (mode === "off") continue;
      if (mode === FOLLOW) { params.push({ ...p, mode }); continue; }
      const spec = widget(node, p.name)?.value ?? "";
      if (p.kind === "combo" && !tgs.length) continue; // "no ... found" says it all
      if (p.kind === "combo" && !tgs.some((t) => widget(t, p.target))) {
        // ifPresent: no loader of that sort here (e.g. no checkpoint loader in a
        // diffusion-model workflow) just leaves it out; an error only if nothing is left.
        (p.ifPresent ? absent : errors).push(`${p.name}: no ${kind.noun} here has ${p.target} (${p.absentHint ?? `set ${p.mode} to off`})`);
        continue;
      }
      const opts = p.kind === "combo" ? comboOptions(tgs.map((t) => widget(t, p.target)).find(Boolean)) : null;
      const res = p.kind !== "combo" ? expandNumbers(spec, p.kind)
        : p.select ? p.select(node, opts, H) : expandCombo(spec, opts);
      errors.push(...res.errors.map((e) => `${p.name}: ${e}`));
      if (res.values.length) params.push({ ...p, mode, values: res.values });
      else if (!res.errors.length) errors.push(`${p.name}: no values`);
    }
    if (!params.length && !errors.length) errors.push(...absent);
    if (!tgs.length) errors.unshift(isConnected(node) ? `what is wired in is not a ${kind.noun}` : `no ${kind.noun} found`);
    // A target widget that rounds (ComfyUI rounds float widgets to their step
    // by default) would turn finer values into duplicates: say so.
    const warnings = [];
    for (const p of params) {
      if (p.kind !== "float" || !p.values) continue;
      const r = tgs.map((t) => widget(t, p.target)?.options?.round).find((x) => typeof x === "number" && x > 0);
      if (r && p.values.some((v) => Math.abs(Math.round(v / r) * r - v) > 1e-9)) {
        warnings.push(`${p.name} is rounded to ${r} by the ${kind.noun}; for finer values set Settings › Lite Graph › ` +
          `Node Widget › Float widget rounding decimal places (then reload)`);
      }
    }
    return { node, kind, tgs, params, errors, warnings, ok: tgs.length > 0 && errors.length === 0 && params.length > 0 };
  }

  const active = (n) => widget(n, "enabled")?.value && n.mode !== 2 && n.mode !== 4; // 2 muted, 4 bypassed

  // Every active sweep node in the graph, top of the canvas first, with the
  // combined list of swept settings.
  function globalPlan(graph) {
    const plans = graphNodes(graph).filter((n) => kindOf(n) && active(n))
      // A kind's `order` puts it first (changing slowest): a model changes once
      // per sweep of everything else, not every run. Then top of the canvas first.
      .sort((a, b) => (kindOf(a).order ?? 0) - (kindOf(b).order ?? 0)
        || (a.pos?.[1] ?? 0) - (b.pos?.[1] ?? 0) || (a.pos?.[0] ?? 0) - (b.pos?.[0] ?? 0))
      .map(buildPlan);
    // Slowest first. A parameter's own `order` can move it out of its node's
    // place (Checkpoint Sweep's clips change fastest of all, the model slowest).
    const rank = (s) => s.p.order ?? s.pl.kind.order ?? 0;
    const sweep = plans.filter((pl) => pl.ok)
      .flatMap((pl) => pl.params.filter((p) => p.mode === "sweep").map((p) => ({ p, pl })))
      .sort((a, b) => rank(a) - rank(b));
    const total = sweep.reduce((n, s) => n * s.p.values.length, 1);
    return { plans, sweep, total };
  }

  const getIndex = (gp) => (gp.plans.find((pl) => pl.ok)?.node.properties?.sweepIndex ?? 0) % gp.total;
  function setIndex(graph, i) {
    for (const n of graphNodes(graph)) if (kindOf(n)) (n.properties ??= {}).sweepIndex = i;
  }

  // Values for combination `index`, per sweep node (Map node -> {widget: value}).
  function valuesAt(gp, index, rollRandom = true) {
    const out = new Map(gp.plans.filter((pl) => pl.ok).map((pl) => [pl.node, {}]));
    let i = index;
    for (let k = gp.sweep.length - 1; k >= 0; k--) {
      const { p, pl } = gp.sweep[k];
      out.get(pl.node)[keyOf(p)] = p.values[i % p.values.length];
      i = Math.floor(i / p.values.length);
    }
    for (const pl of gp.plans) {
      if (!pl.ok) continue;
      const vals = out.get(pl.node);
      for (const p of pl.params) {
        if (p.mode === "random") vals[keyOf(p)] = rollRandom ? p.values[Math.floor(Math.random() * p.values.length)] : "random";
        if (p.mode === "fixed") vals[keyOf(p)] = p.values[0];
        if (p.mode === FOLLOW) vals[keyOf(p)] = FOLLOW;
      }
    }
    return out;
  }

  // ctx = {index, total, plans, graph}: the run being described / applied.
  function describe(pl, vals, ran = false, ctx) {
    if (pl.kind.describe) return pl.kind.describe(pl, vals, ran, H, ctx);
    const kind = pl.kind;
    const bits = [];
    for (const p of kind.params) {
      const v = vals[keyOf(p)];
      if (v === undefined) continue;
      if (p.target === "steps") bits.push(`${v} st`);
      else if (p.target === "cfg") bits.push(`cfg ${v}`);
      else if (p.label) bits.push(`${p.label} ${v === FOLLOW ? "= model" : v}`);
      else bits.push(String(v));
    }
    return bits.join(" · ") || "nothing set";
  }

  // Writes the values into the target nodes' widgets.
  function apply(pl, vals, ctx) {
    if (pl.kind.apply) return pl.kind.apply(pl, vals, H, ctx) ?? [];
    const skipped = [];
    for (const t of pl.tgs) {
      for (const p of pl.kind.params) {
        if (!(p.target in vals)) continue;
        const w = widget(t, p.target);
        if (!w) continue; // e.g. strength_clip on a model-only LoRA loader
        if (t.inputs?.some((inp) => inp.widget?.name === p.target && inp.link != null)) {
          skipped.push(`${p.target} on #${t.id} is linked`);
          continue;
        }
        const v = vals[p.target] === FOLLOW ? widget(t, p.follows)?.value : vals[p.target];
        if (v === undefined) continue;
        // Loaders of different sorts list different files (Load Diffusion Model vs
        // the GGUF loader): never give one a name it does not have.
        if (p.kind === "combo" && !comboOptions(w).includes(v)) {
          skipped.push(`${p.target} on #${t.id}: not in its list`);
          continue;
        }
        w.value = v;
        w.callback?.(v);
      }
    }
    return skipped;
  }

  function setStatus(node, text) {
    node.__sweepStatus = text;
    const w = widget(node, "status");
    if (w) w.value = text;
    node.setDirtyCanvas?.(true, true);
  }

  // Shows on every sweep node what the next run will use.
  function previewAll(graph) {
    const gp = globalPlan(graph);
    const idx = getIndex(gp);
    const vals = valuesAt(gp, idx, false);
    const ctx = { index: idx, total: gp.total, plans: gp.plans, graph };
    const shared = gp.plans.filter((pl) => pl.ok).length > 1 ? " across all sweep nodes" : "";
    for (const n of graphNodes(graph)) {
      if (!kindOf(n)) continue;
      try { kindOf(n).refreshUI?.(n, H); } catch (e) { console.warn("sweep: refreshUI failed", e); }
      const pl = gp.plans.find((x) => x.node === n);
      if (!pl) { setStatus(n, n.mode === 4 ? "bypassed" : n.mode === 2 ? "muted" : "off"); continue; }
      if (!pl.ok) { setStatus(n, pl.errors.join("; ") || "every setting is off"); continue; }
      const head = gp.sweep.length ? `${gp.total} combinations${shared} (set Run count to ${gp.total}). Next #${idx + 1}` : "Next";
      const on = pl.targetText ?? (isConnected(n) ? ` → ${pl.tgs.map(nameOf).join(", ")}` : ` → all ${pl.tgs.length} ${pl.kind.noun}(s)`);
      const warn = pl.warnings.length ? ` ⚠ ${pl.warnings.join("; ")}` : "";
      setStatus(n, `${head}: ${describe(pl, vals.get(n), false, ctx)}${on}${warn}`);
    }
  }

  // Watches the whole graph: any change anywhere (a widget value, bypass/mute,
  // a node or link added or removed) refreshes every sweep node's status, run
  // count and lists. Right after a queue it stays quiet for a moment, so what
  // the run itself changed (the values set here, a seed's "randomize") leaves
  // the "Ran ..." status in place.
  const sigs = new WeakMap();
  let quietUntil = 0;
  function signature(graph) {
    const parts = [];
    for (const n of graphNodes(graph)) {
      const vals = (n.widgets ?? []).filter((w) => !(kindOf(n) && w.name === "status")).map((w) => {
        const v = w.value;
        if (v === null || typeof v !== "object") return String(v);
        try { return JSON.stringify(v); } catch { return "[object]"; }
      });
      parts.push(`${n.id}|${classOf(n)}|${n.mode}|${vals.join("\u0001")}`);
    }
    const links = graph.links;
    parts.push((links instanceof Map ? [...links.keys()] : Object.keys(links ?? {})).join(","));
    return parts.join("\n");
  }
  const watcher = setInterval(() => {
    for (const g of new Set([app.graph, app.canvas?.graph])) {
      if (!g || !graphNodes(g).some((n) => kindOf(n))) continue;
      let sig;
      try { sig = signature(g); } catch { continue; }
      if (sig === sigs.get(g)) continue;
      const first = !sigs.has(g);
      sigs.set(g, sig);
      if (!first && performance.now() >= quietUntil) previewAll(g);
    }
  }, 500);
  const stop = () => clearInterval(watcher);

  // Once per queued prompt (the first sweep node's hook does the work for all).
  let ranThisPrompt = false;
  function beforeQueued(graph) {
    if (ranThisPrompt) return;
    ranThisPrompt = true;
    queueMicrotask(() => { ranThisPrompt = false; });
    quietUntil = performance.now() + 1500;
    const gp = globalPlan(graph);
    if (!gp.plans.some((pl) => pl.ok)) return previewAll(graph);
    const idx = getIndex(gp);
    const vals = valuesAt(gp, idx, true);
    const ctx = { index: idx, total: gp.total, plans: gp.plans, graph };
    const next = gp.sweep.length ? (idx + 1) % gp.total : 0;
    setIndex(graph, next);
    for (const pl of gp.plans) {
      if (!pl.ok) { setStatus(pl.node, pl.errors.join("; ") || "every setting is off"); continue; }
      const skipped = apply(pl, vals.get(pl.node), ctx);
      try { pl.kind.afterApply?.(pl, vals.get(pl.node), H, ctx); } catch (e) { console.warn("sweep: afterApply failed", e); }
      const tag = gp.sweep.length ? `#${idx + 1}/${gp.total} ` : "";
      const done = gp.sweep.length && next === 0 ? " (sweep done, starts over)" : "";
      setStatus(pl.node, `Ran ${tag}${describe(pl, vals.get(pl.node), true, ctx)}${done}${skipped.length ? ` [skipped: ${skipped.join(", ")}]` : ""}`);
    }
  }

  // An image has to make itself again: its workflow already holds the values its
  // run used, so a sweep left on would replace them on the next run. The copy of
  // the workflow sent with each run (and saved in the image) has every sweep node
  // switched off; the open workflow keeps sweeping.
  function sweepsOff(workflow) {
    const out = structuredClone(workflow);
    const lists = [out.nodes, ...(out.definitions?.subgraphs ?? []).map((s) => s.nodes)];
    for (const n of lists.flatMap((l) => l ?? [])) {
      if (!KINDS[n.type]) continue;
      if (Array.isArray(n.widgets_values)) n.widgets_values[0] = false; // enabled, the first widget
      if (n.widgets_values_named) n.widgets_values_named.enabled = false;
    }
    return out;
  }
  const queuePrompt = api.queuePrompt;
  api.queuePrompt = function (number, data, ...rest) {
    const sent = data?.workflow ? { ...data, workflow: sweepsOff(data.workflow) } : data;
    return queuePrompt.call(this, number, sent, ...rest);
  };

  // Images saved before that still have their sweeps on: off when one is loaded.
  let loadingImage = 0;
  const handleFile = app.handleFile;
  app.handleFile = async function (file) {
    const image = /^(image|video)\//.test(file?.type ?? "");
    if (image) loadingImage++;
    try {
      return await handleFile.apply(this, arguments);
    } finally {
      if (image) loadingImage--;
    }
  };

  const later = (graph) => setTimeout(() => previewAll(graph ?? app.graph), 0);

  function setup(nodeType) {
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      const node = this;
      node.properties ??= {};
      node.properties.sweepIndex ??= 0;

      // Read-only in effect: an edit is put back to the last status text.
      const status = node.addWidget("text", "status", "", () => {
        setTimeout(() => { status.value = node.__sweepStatus ?? ""; node.setDirtyCanvas?.(true, true); }, 0);
      }, { serialize: false });
      status.serializeValue = () => undefined;
      node.addWidget("button", "restart sweep", null, () => {
        setIndex(node.graph, 0);
        previewAll(node.graph);
      }, { serialize: false });

      for (const w of node.widgets) {
        if (w === status || w.type === "button") continue;
        const cb = w.callback;
        w.callback = function () {
          const res = cb?.apply(this, arguments);
          setIndex(node.graph, 0); // a changed sweep starts over
          later(node.graph);
          return res;
        };
      }

      widget(node, "enabled").beforeQueued = () => {
        if (node.graph) beforeQueued(node.graph);
      };

      node.setSize?.([Math.max(node.size?.[0] ?? 0, 440), node.size?.[1] ?? 0]);
      later(node.graph);
      return r;
    };

    const configure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = configure?.apply(this, arguments);
      if (loadingImage) widget(this, "enabled").value = false;
      later(this.graph);
      return r;
    };

    const connections = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function (type) {
      const r = connections?.apply(this, arguments);
      if (type === 1 /* input */ && this.graph) {
        setIndex(this.graph, 0); // different targets: the sweep starts over
        later(this.graph);
      }
      return r;
    };

    const removed = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      const r = removed?.apply(this, arguments);
      later(app.graph);
      return r;
    };
  }

  // For a kind's own UI: a changed setting starts the sweep over / refreshes the preview.
  const restart = (graph) => { if (graph) { setIndex(graph, 0); later(graph); } };

  return { version: ENGINE_VERSION, KINDS, setup, restart, refresh: later, H, stop };
}

function sweepEngine(app) {
  const cur = window.__comfySweepEngine;
  if (!cur || (cur.version ?? 0) < ENGINE_VERSION) window.__comfySweepEngine = createEngine(app, cur);
  return window.__comfySweepEngine;
}

sweepEngine(app).KINDS.SamplerSweep = {
  noun: "KSampler",
  params: [
    { name: "sampler", mode: "sampler_mode", target: "sampler_name", kind: "combo" },
    { name: "scheduler", mode: "scheduler_mode", target: "scheduler", kind: "combo" },
    { name: "steps", mode: "steps_mode", target: "steps", kind: "int" },
    { name: "cfg", mode: "cfg_mode", target: "cfg", kind: "float" },
  ],
};

app.registerExtension({
  name: "SamplerSweep",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name === "SamplerSweep") sweepEngine(app).setup(nodeType);
  },
});
