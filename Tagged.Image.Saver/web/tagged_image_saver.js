import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_TYPES = ["TaggedImageSaver", "SaveImage"];  // SaveImage is replaced by the tagged saver

function stem(value) {
  return String(value).split(/[\\/]/).pop().replace(/\.json$/i, "").trim();
}

function titleWorkflowName() {
  return document.title
    .replace(/^(\[[^\]]*\]\s*)+/, "")
    .replace(/^\*\s*/, "")
    .replace(/\s+-\s+ComfyUI.*$/i, "");
}

const NAME_SOURCES = [
  () => app.extensionManager?.workflow?.activeWorkflow?.filename,
  () => app.extensionManager?.workflow?.activeWorkflow?.path,
  () => app.workflowManager?.activeWorkflow?.name,
  titleWorkflowName,
];

export function activeWorkflowName() {
  for (const source of NAME_SOURCES) {
    try {
      const value = source();
      if (value && stem(value)) return stem(value);
    } catch {
      continue;
    }
  }
  return "unsaved";
}

function resolveWorkflowName(widget) {
  const typed = typeof widget.value === "string" ? widget.value.trim() : "";
  return !typed || typed.toLowerCase() === "auto" ? activeWorkflowName() : typed;
}

// --- piped_metadata: one checkbox per item ---------------------------------
// The unticked names live in the hidden piped_off widget; the checkboxes are only its face.
const LOADERS = { "Load Image with Metadata (Image Saver)": "image" };
const POLL_MS = 500; // catches connecting, workflow loading, uploads and image changes alike

function originOf(graph, input) {
  if (input?.link == null) return null;
  const link = graph?.links?.get?.(input.link) ?? graph?.links?.[input.link];
  return link ? graph.getNodeById(link.origin_id) : null;
}

/** null: not connected. {key, file}: file is null when the loader can't be reached from here. */
function pipedSource(node) {
  const input = node.inputs?.find((i) => i.name === "piped_metadata");
  if (input?.link == null) return null;
  let origin = originOf(node.graph, input);
  for (let hops = 0; origin && hops < 20; hops++) {
    const fileWidget = LOADERS[origin.type];
    if (fileWidget) {
      if (origin.inputs?.find((i) => i.name === fileWidget)?.link != null) break;
      const file = origin.widgets?.find((w) => w.name === fileWidget)?.value;
      return typeof file === "string" && file ? { key: `file:${file}`, file } : { key: "file:", file: null };
    }
    const next = origin.type === "Reroute" ? origin.inputs?.[0] : origin.inputs?.find((i) => i.type === "METADATA");
    origin = originOf(origin.graph, next);
  }
  return { key: `link:${input.link}`, file: null };
}

async function readItems(file) {
  const meta = await api.fetchApi(`/image_saver/image_metadata?filename=${encodeURIComponent(file)}`);
  if (!meta.ok) return [];
  const reply = await api.fetchApi("/tagged_image_saver/piped_items", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(await meta.json()),
  });
  return reply.ok ? (await reply.json()).items ?? [] : [];
}

function setupPiped(node) {
  const store = node.widgets?.find((w) => w.name === "piped_off");
  if (!store) return;
  store.hidden = true;

  const readOff = () => {
    try {
      const got = JSON.parse(store.value || "[]");
      return new Set(Array.isArray(got) ? got : []);
    } catch {
      return new Set(String(store.value).split(",").map((s) => s.trim()).filter(Boolean));
    }
  };

  let shown = "[]";
  const show = (items) => {
    const wanted = JSON.stringify(items);
    if (wanted === shown) return;
    shown = wanted;
    const before = node.computeSize()[1];
    for (const w of node.widgets.filter((w) => w.taggedPiped)) node.removeWidget(w);
    const off = readOff();
    for (const [name, value] of items) {
      const text = String(value).replace(/\s+/g, " ");
      const box = node.addWidget("toggle", `piped: ${name}`, !off.has(name), (on) => {
        const now = readOff();
        if (on) now.delete(name);
        else now.add(name);
        store.value = now.size ? JSON.stringify([...now]) : "";
      }, { serialize: false, on: "save", off: "skip" });
      box.label = `${name}: ${text.length > 60 ? text.slice(0, 59) + "…" : text}`;
      box.tooltip = String(value);
      box.serialize = false;
      box.taggedPiped = name;
    }
    const after = node.computeSize()[1];
    const height = after < before ? node.size[1] - (before - after) : node.size[1];
    node.setSize([node.size[0], Math.max(height, after)]);
    node.setDirtyCanvas?.(true, true);
  };

  let current = null;
  const poll = async () => {
    const off = readOff(); // undo and paste restore piped_off without touching the checkboxes
    for (const w of node.widgets ?? []) {
      if (w.taggedPiped && w.value === off.has(w.taggedPiped)) w.value = !off.has(w.taggedPiped);
    }
    const source = pipedSource(node);
    const key = source?.key ?? null;
    if (key === current) return;
    current = key;
    if (!source?.file) return show([]);
    try {
      const items = await readItems(source.file);
      if (current === key) show(items); // else a newer choice is already being read
    } catch (error) {
      console.warn("Tagged Image Saver: could not list the piped metadata", error);
    }
  };
  const timer = setInterval(poll, POLL_MS);

  // What the run really received, e.g. after an Edit Metadata node or from inside a subgraph.
  node.taggedShowPiped = (items) => {
    if (Array.isArray(items) && pipedSource(node)) show(items);
  };
  const onRemoved = node.onRemoved;
  node.onRemoved = function () {
    clearInterval(timer);
    return onRemoved?.apply(this, arguments);
  };
}

app.registerExtension({
  name: "TaggedImageSaver.WorkflowName",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODE_TYPES.includes(nodeData.name)) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);

      const nameWidget = this.widgets?.find((w) => w.name === "workflow_name");
      if (nameWidget) nameWidget.serializeValue = () => resolveWorkflowName(nameWidget);

      const lastSaved = this.addWidget("text", "last_saved", "", () => {}, { serialize: false });
      lastSaved.serialize = false;
      this.taggedLastSaved = lastSaved;
      setupPiped(this);

      return result;
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      this.taggedShowPiped?.(message?.piped);
      const saved = message?.text?.[0];
      if (saved && this.taggedLastSaved) {
        this.taggedLastSaved.value = saved;
        this.setDirtyCanvas?.(true, true);
      }
    };
  },
});
