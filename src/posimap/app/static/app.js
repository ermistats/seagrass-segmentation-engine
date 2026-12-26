"use strict";
const $ = (id) => document.getElementById(id);
const canvas = $("map"), ctx = canvas.getContext("2d");
const S = { scene: 0, info: null, discs: [], places: [], img: {}, view: "classes", cls: 1, k: 1, x: 0, y: 0, busy: 0, seq: 0 };
const FIXED = ["trees", "network", "disagreement"];
const EXPLAIN = {
  classes: "", confidence: "Darker blue: more certain.", photo: "",
  trees: "Expert 1 alone: judges each pixel by measured colour, contrast and texture.",
  network: "Expert 2 alone: judges by the shape and setting of a patch.",
  disagreement: "Orange: the two experts see different things.",
};

const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const send_ = (path, body) => fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

/** Waits until the engine has opened a mosaic; `tell` hears the stage it is at. */
async function ready(scene, tell = () => {}) {
  for (;;) {
    const r = await send_(`api/open?scene=${scene}`, {}), j = await r.json();
    if (!r.ok) throw new Error(j.error);
    if (j.ready) return;
    tell(j.stage);
    await sleep(400);
  }
}
/** A request about the open mosaic. The server keeps two in memory; one that was put away is opened again. */
async function ask(path, body) {
  const scene = S.scene, to = `api/${path}${path.includes("?") ? "&" : "?"}scene=${scene}`;
  let r = await send_(to, body);
  if (r.status === 409) { await ready(scene); r = await send_(to, body); }
  if (!r.ok) throw new Error((await r.json()).error || r.statusText);
  return r;
}
const post = async (path, body) => (await ask(path, body)).json();
const picture = async (path) => createImageBitmap(await (await ask(path)).blob());
const ha = (v) => v == null ? "–" : (v < 10 ? v.toFixed(2) : v.toFixed(1)) + " ha";
const pct = (v) => v == null ? "–" : Math.round(100 * v) + " %";
const colour = (code) => S.info.classes.find((c) => c.code === code).colour;

function busy(on, text = "Updating the map") { S.busy += on ? 1 : -1; $("busy").hidden = S.busy === 0; if (on) $("busy").textContent = text; }

function resize() {
  const d = devicePixelRatio || 1, r = canvas.getBoundingClientRect();
  canvas.width = Math.round(r.width * d); canvas.height = Math.round(r.height * d);
  draw();
}
function fit() {
  const r = canvas.getBoundingClientRect();
  S.k = Math.min(r.width / S.info.width, r.height / S.info.height) * 0.96;
  S.x = (r.width - S.k * S.info.width) / 2; S.y = (r.height - S.k * S.info.height) / 2;
}
let queued = false;
function draw() { if (!queued) { queued = true; requestAnimationFrame(paint); } }
function paint() {
  queued = false;
  if (!S.info) return;
  const d = devicePixelRatio || 1, r = canvas.getBoundingClientRect(), w = S.info.width, h = S.info.height;
  ctx.setTransform(d, 0, 0, d, 0, 0);
  ctx.clearRect(0, 0, r.width, r.height);
  ctx.translate(S.x, S.y); ctx.scale(S.k, S.k);
  ctx.imageSmoothingEnabled = S.k < 2;
  if (S.img.photo) ctx.drawImage(S.img.photo, 0, 0, w, h);
  const top = S.img[S.view];
  if (S.view !== "photo" && top) { ctx.globalAlpha = $("alpha").value / 100; ctx.drawImage(top, 0, 0, w, h); ctx.globalAlpha = 1; }
  const px = 1 / S.k;
  for (const [x, y] of S.places) {
    ctx.beginPath(); ctx.arc(x, y, 13 * px, 0, 7); ctx.lineWidth = 5 * px; ctx.strokeStyle = "#fff"; ctx.stroke();
    ctx.lineWidth = 2.5 * px; ctx.strokeStyle = "#005caf"; ctx.setLineDash([5 * px, 4 * px]); ctx.stroke(); ctx.setLineDash([]);
  }
  for (const [x, y, q, c] of S.discs) {
    ctx.beginPath(); ctx.arc(x, y, Math.max(q, 5 * px), 0, 7); ctx.fillStyle = colour(c); ctx.fill();
    ctx.lineWidth = 2 * px; ctx.strokeStyle = "#fff"; ctx.stroke();
  }
  const goal = 120 / S.k * S.info.res, p = 10 ** Math.floor(Math.log10(goal));
  const m = [5, 2, 1].map((f) => f * p).find((v) => v <= goal);
  $("scale").firstElementChild.style.width = m / S.info.res * S.k + "px";
  $("scale").lastElementChild.textContent = m >= 1000 ? m / 1000 + " km" : m + " m";
}

function panel() {
  const i = S.info, zone = $("zone"), now = zone.value;
  zone.replaceChildren(...Object.keys(i.areas).map((k) => new Option(k === "all" ? "Whole map" : k, k)));
  zone.value = now in i.areas ? now : "10-150 m from shore" in i.areas ? "10-150 m from shore" : "all";
  const a = i.areas[zone.value];
  const parts = [[1, a.canopy_ha], [5, a.thin_ha], [2, a.sand_ha], [3, a.rock_ha], [4, a.hidden_ha]];
  const sum = parts.reduce((s, q) => s + q[1], 0) || 1;
  $("bar").replaceChildren(...parts.map(([c, v]) => { const e = document.createElement("i"); e.style.cssText = `width:${100 * v / sum}%;background:${colour(c)}`; e.title = i.classes.find((q) => q.code === c).name; return e; }));
  const rows = [["Canopy seen", ha(a.canopy_ha)], ["Share of visible seabed", pct(a.canopy_share_of_visible)], ["Seabed visible", pct(a.visible_share)],
    ["Canopy, upper bound", ha(a.canopy_upper_ha)], ["Sand", ha(a.sand_ha)], ["Rock with algae", ha(a.rock_ha)]];
  $("areas").replaceChildren(...rows.flatMap(([t, v]) => { const x = document.createElement("dt"), y = document.createElement("dd"); x.textContent = t; y.textContent = v; return [x, y]; }));
  const n = S.discs.length;
  $("count").textContent = n ? `${n} label${n > 1 ? "s" : ""} in use` : S.places.length ? "Dashed circles: places where the map is unsure." : "";
  $("undo").disabled = $("clear").disabled = !n;
}
async function layers() {
  const v = S.info.version, n = S.scene;
  const [a, b] = await Promise.all(["classes", "confidence"].map((q) => picture(`layer/${q}.png?v=${v}`)));
  if (n === S.scene && v === S.info.version) { S.img.classes = a; S.img.confidence = b; draw(); }
}
async function view(name) {
  S.view = name;
  document.querySelectorAll("[data-view]").forEach((q) => q.classList.toggle("on", q.dataset.view === name));
  $("explain").textContent = EXPLAIN[name];
  draw();
  if (FIXED.includes(name) && !S.img[name]) {
    const n = S.scene;
    busy(true, "Asking the engine");
    try { const p = await picture(`layer/${name}.png`); if (n === S.scene) { S.img[name] = p; draw(); } } catch (e) { $("explain").textContent = "Not shown: " + e.message; } finally { busy(false); }
  }
}
async function send() {
  const seq = ++S.seq;
  panel(); draw(); busy(true);
  try {
    const info = await post("labels", { discs: S.discs });
    if (seq === S.seq) { S.info = info; panel(); await layers(); }
  } catch (e) { $("count").textContent = "Not updated: " + e.message; } finally { busy(false); }
}
function choose(c) {
  S.cls = c;
  for (const b of $("classes").children) b.setAttribute("aria-checked", b.dataset.code == c);
}
const at = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
const inside = (x, y) => x >= 0 && y >= 0 && x < S.info.width && y < S.info.height;

let down = null;
canvas.addEventListener("pointerdown", (e) => { if (e.button === 0) { down = { p: at(e), x: S.x, y: S.y, moved: false }; canvas.setPointerCapture(e.pointerId); } });
canvas.addEventListener("pointermove", (e) => {
  if (!S.info) return;
  const [a, b] = at(e);
  if (down) {
    if (Math.hypot(a - down.p[0], b - down.p[1]) > 4) { down.moved = true; canvas.classList.add("drag"); }
    if (down.moved) { S.x = down.x + a - down.p[0]; S.y = down.y + b - down.p[1]; draw(); }
  }
  const x = (a - S.x) / S.k, y = (b - S.y) / S.k, i = S.info;
  $("read").textContent = inside(x, y) ? `${(i.origin[0] + x * i.res).toFixed(1)} E   ${(i.origin[1] - y * i.res).toFixed(1)} N` : "";
});
canvas.addEventListener("pointerup", (e) => {
  canvas.classList.remove("drag");
  const d = down; down = null;
  if (!d || d.moved) return;
  const [a, b] = at(e), x = (a - S.x) / S.k, y = (b - S.y) / S.k;
  if (!inside(x, y)) return;
  S.discs.push([Math.round(x), Math.round(y), +$("radius").value, S.cls]);
  S.places = S.places.filter((p) => Math.hypot(p[0] - x, p[1] - y) > 40);
  send();
});
canvas.addEventListener("pointercancel", () => { down = null; canvas.classList.remove("drag"); });
function zoom(f, a, b) { const k = Math.min(Math.max(S.k * f, 0.02), 24); S.x = a - (a - S.x) * k / S.k; S.y = b - (b - S.y) * k / S.k; S.k = k; draw(); }
canvas.addEventListener("wheel", (e) => { e.preventDefault(); zoom(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)), ...at(e)); }, { passive: false });
addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || /SELECT/.test(e.target.tagName)) return;
  const r = canvas.getBoundingClientRect(), mid = [r.width / 2, r.height / 2];
  if (e.key >= "1" && e.key <= "5") choose(+e.key);
  else if (e.key === "+" || e.key === "=") zoom(1.4, ...mid);
  else if (e.key === "-") zoom(1 / 1.4, ...mid);
  else if (e.key === "0") { fit(); draw(); }
});
document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => view(b.dataset.view)));
$("alpha").addEventListener("input", draw);
$("zone").addEventListener("change", panel);
const radius = () => { $("radiusOut").textContent = ($("radius").value * (S.info?.res ?? 0.25)).toFixed(1) + " m"; };
$("radius").addEventListener("input", radius);
$("undo").addEventListener("click", () => { S.discs.pop(); send(); });
$("clear").addEventListener("click", () => { S.discs = []; send(); });
$("suggest").addEventListener("click", async () => { busy(true); try { S.places = (await post("suggest", { n: 8 })).places; panel(); draw(); } finally { busy(false); } });
$("export").addEventListener("click", async () => {
  $("export").disabled = true; $("saved").textContent = "Saving";
  try { const f = (await post("export", {})).files; $("saved").textContent = `Saved ${f.length} files in ${f[0].replace(/[^/\\]+$/, "")}`; }
  catch (e) { $("saved").textContent = "Not saved: " + e.message; } finally { $("export").disabled = false; }
});
addEventListener("resize", resize);

async function open(n) {
  S.scene = n; S.info = null; S.places = []; S.discs = []; S.img = {};
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, canvas.width, canvas.height);
  document.body.classList.add("closed");
  [...$("scenes").children].forEach((b, i) => b.classList.toggle("on", i === n));
  busy(true, "Opening");
  try {
    await ready(n, (stage) => { if (n === S.scene) $("busy").textContent = "Engine: " + stage; });
    if (n !== S.scene) return;
    const info = await (await ask("info")).json();
    if (n !== S.scene) return;
    S.info = info; S.discs = info.discs;
    document.title = info.name + " – posimap";
    $("name").textContent = info.name;
    $("where").textContent = `${(info.width * info.res).toFixed(0)} × ${(info.height * info.res).toFixed(0)} m, ${info.crs ?? "no coordinate system"}`;
    $("classes").replaceChildren(...info.classes.map((c) => {
      const b = document.createElement("button"), i = document.createElement("i"), k = document.createElement("kbd");
      b.dataset.code = c.code; b.setAttribute("role", "radio"); i.style.background = c.colour; k.textContent = c.code;
      b.append(i, c.name[0].toUpperCase() + c.name.slice(1), k); b.addEventListener("click", () => choose(c.code)); return b;
    }));
    for (const b of document.querySelectorAll("[data-view]")) {
      const v = b.dataset.view;
      b.disabled = v === "disagreement" ? info.experts.length < 2 : ["trees", "network"].includes(v) && !info.experts.includes(v);
    }
    document.body.classList.remove("closed");
    choose(S.cls); radius(); panel(); resize(); fit(); draw();
    S.img.photo = await picture("photo.jpg"); draw();
    await layers();
    if (FIXED.includes(S.view)) await view(S.view);
  } catch (e) {
    if (n === S.scene) $("where").textContent = "Could not open: " + e.message;
  } finally { busy(false); }
}
(async () => {
  const names = (await (await fetch("api/scenes")).json()).scenes;
  if (names.length > 1) {
    $("name").hidden = true;
    if (names.length <= 9) {
      $("scenes").replaceChildren(...names.map((n, i) => {
        const b = document.createElement("button"); b.textContent = n; b.addEventListener("click", () => open(i)); return b;
      }));
      $("scenes").hidden = false;
    } else {
      $("many").replaceChildren(...names.map((n, i) => new Option(n, i)));
      $("many").addEventListener("change", () => open(+$("many").value));
      $("many").hidden = false;
    }
  }
  open(0);
})();
