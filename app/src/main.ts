import "./styles.css";
import { convertFileSrc } from "@tauri-apps/api/core";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { ask, open, save } from "@tauri-apps/plugin-dialog";
import { isPermissionGranted, requestPermission, sendNotification } from "@tauri-apps/plugin-notification";
import * as api from "./api";
import type { Detection, Device, Frame } from "./api";

const IMAGE_EXT = ["jpg", "jpeg", "png", "bmp", "webp", "gif", "tif", "tiff"];
const VIDEO_EXT = ["mp4", "mov", "mkv", "avi", "webm", "m4v", "wmv", "mpg", "mpeg", "ts"];

interface Item extends Omit<api.MediaInfo, "kind"> {
  /** a stream is a saved address, watched live; it has no size, length or stored results */
  kind: api.MediaInfo["kind"] | "stream";
  /** names this item's saved results */
  id: string;
  /** size and modified time of the file when it was last opened */
  stamp: string;
  /** the file could not be opened; its entry and results are kept */
  missing: boolean;
  /** what is happening to this file, shown as a chip in the list */
  job?: { text: string; kind: "busy" | "done" | "warn" | "failed" | "" };
  /** a zone and counting line drawn on this file */
  areas?: api.Areas;
  /** the part of a video to analyse */
  range?: api.Range;
  path: string;
  name: string;
  /** what the webview shows: the file itself, or a converted copy */
  src: string;
  previewed: boolean;
  /** images have a single frame at time 0 */
  frames: Frame[] | null;
  /** how the current frames were produced, for exports */
  run?: { model: string; device: Device; sampleFps: number; partial: boolean };
}

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const image = $<HTMLImageElement>("image");
const video = $<HTMLVideoElement>("video");
const overlay = $<HTMLCanvasElement>("overlay");
const timeline = $<HTMLCanvasElement>("timeline");
const threshold = $<HTMLInputElement>("threshold");
const modelSelect = $<HTMLSelectElement>("model");
const deviceSelect = $<HTMLSelectElement>("device");
const rateSelect = $<HTMLSelectElement>("rate");
const showLabels = $<HTMLInputElement>("show-labels");
const slicesSelect = $<HTMLSelectElement>("slices");
const skipStill = $<HTMLInputElement>("skip-still");
const showLegend = $<HTMLInputElement>("show-legend");
const blur = $<HTMLInputElement>("blur");
const heatmap = $<HTMLInputElement>("heatmap");
const progress = $<HTMLProgressElement>("progress");

let models: api.Model[] = [];
let ffmpeg = false;
const items: Item[] = [];
let current: Item | null = null;
const hidden = new Set<number>();
let hover = -1;
let busy = false;
let cancelled = false;

/** Models that look for whatever is typed. Their ids carry the list: `find:hard hat,forklift`. */
const isOpen = (id: string) => /^find(-accurate)?(:|$)/.test(id);

/** What to look for, read the same way as the program does. */
const phrases = (list: string) => [...new Set(list.split(",").map((p) => p.trim().toLowerCase()).filter(Boolean))].slice(0, 20);

/** The class names of a model, by id. */
function namesOf(id: string | undefined): string[] {
  if (id && isOpen(id)) return phrases(id.slice(id.indexOf(":") + 1 || id.length));
  return models.find((m) => m.id === id)?.labels ?? [];
}

/** The model to detect with: the one selected, with the typed list if it takes one. */
function chosenModel(): string {
  const id = modelSelect.value;
  return isOpen(id) ? `${id}:${phrases($<HTMLInputElement>("find-text").value).join(",")}` : id;
}

/** False, with a message, while there is nothing to look for. */
function readyToDetect(): boolean {
  $("find-wrap").hidden = !isOpen(modelSelect.value);
  if (!chosenModel().endsWith(":")) return true;
  status("Type what to look for, next to the model.", true);
  $("find-text").focus();
  return false;
}

/** Class name according to the model that produced the item's results. */
const label = (classId: number, item: Item | null = current) => namesOf(item?.run?.model)[classId] ?? `class ${classId}`;
const color = (classId: number) => `hsl(${(classId * 137.5) % 360} 85% 60%)`;
const baseName = (path: string) => path.split(/[\\/]/).pop() ?? path;
const stem = (path: string) => baseName(path).replace(/\.[^.]+$/, "");
const extension = (path: string) => path.split(".").pop()?.toLowerCase() ?? "";
const number = (d: Detection) => (d.track_id === undefined ? "" : ` #${d.track_id}`);
const clockText = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
/** Addresses that can be kept in the list. A file played live is added as a file instead. */
const STREAM_ADDRESS = /^(?:(?:rtsps?|https?|rtmp|udp|srt):\/\/|webcam:)\S/i;
/** Hides the user name and password in any address within `text`. */
const withoutLogin = (text: string) => text.replace(/(:\/\/)[^/\s]*@/g, "$1");

function status(message: string, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}

const visible = (dets: Detection[]) =>
  dets.filter((d) => d.score >= Number(threshold.value) && !hidden.has(d.class_id));

/** Index of the last analysed frame at or before `time`. */
function frameIndex(frames: Frame[], time: number): number {
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid].time <= time + 1e-3) lo = mid;
    else hi = mid - 1;
  }
  return frames.length ? lo : -1;
}

function currentDetections(): Detection[] {
  if (!current?.frames) return [];
  const i = current.kind === "image" ? 0 : frameIndex(current.frames, video.currentTime);
  const frame = current.frames[i];
  if (!frame) return [];
  // While a video is still being analysed, don't hold the newest boxes over footage not reached yet.
  const unreached = current.run?.partial && i === current.frames.length - 1 && video.currentTime > frame.time + 1;
  return unreached ? [] : visible(frame.detections);
}

// ---------- drawing ----------

function fitCanvas(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  // Extra pixels for the zoomed picture, so boxes stay sharp.
  const ratio = window.devicePixelRatio * (canvas === overlay ? Math.min(view.zoom, 4) : 1);
  const w = Math.round(canvas.clientWidth * ratio);
  const h = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h });
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
  return ctx;
}

/** How far the picture is zoomed and moved within the stage. */
const view = { zoom: 1, x: 0, y: 0 };

function applyView() {
  const stage = $("stage");
  // The picture always covers the stage.
  view.x = Math.min(0, Math.max(stage.clientWidth * (1 - view.zoom), view.x));
  view.y = Math.min(0, Math.max(stage.clientHeight * (1 - view.zoom), view.y));
  $("view").style.transform = view.zoom === 1 ? "" : `translate(${view.x}px, ${view.y}px) scale(${view.zoom})`;
  drawBoxes();
}

/** A pointer position in the media's own pixels. */
function toMedia(e: MouseEvent): api.Point {
  const rect = overlay.getBoundingClientRect();
  const { scale, x, y } = placement();
  return [((e.clientX - rect.left) / view.zoom - x) / scale, ((e.clientY - rect.top) / view.zoom - y) / scale];
}

/** Where the letterboxed media sits inside the stage. */
function placement() {
  const scale = Math.min(overlay.clientWidth / current!.width, overlay.clientHeight / current!.height);
  return {
    scale,
    x: (overlay.clientWidth - current!.width * scale) / 2,
    y: (overlay.clientHeight - current!.height * scale) / 2,
  };
}

function drawBoxes() {
  if (live) return drawLive();
  const ctx = fitCanvas(overlay);
  if (!current) return;
  const { scale, x, y } = placement();
  if (heatmap.checked) drawHeat(ctx, x, y, scale);
  // Lines and text keep their size on screen when zoomed.
  const k = 1 / view.zoom;
  ctx.font = `${12 * k}px 'Segoe UI', sans-serif`;
  ctx.textBaseline = "middle";
  currentDetections().forEach((d, i) => {
    const [x1, y1, x2, y2] = d.box;
    const left = x + x1 * scale;
    const top = y + y1 * scale;
    ctx.strokeStyle = ctx.fillStyle = color(d.class_id);
    ctx.lineWidth = (i === hover ? 4 : 2) * k;
    ctx.strokeRect(left, top, (x2 - x1) * scale, (y2 - y1) * scale);
    if (i === hover) {
      ctx.globalAlpha = 0.18;
      ctx.fillRect(left, top, (x2 - x1) * scale, (y2 - y1) * scale);
      ctx.globalAlpha = 1;
    }
    if (showLabels.checked || i === hover) {
      const text = `${label(d.class_id)}${number(d)} ${Math.round(d.score * 100)}%`;
      const ly = Math.max(y, top - 17 * k);
      ctx.fillRect(left - k, ly, ctx.measureText(text).width + 10 * k, 17 * k);
      ctx.fillStyle = "#000";
      ctx.fillText(text, left + 4 * k, ly + 9 * k);
    }
  });
  drawAreas(ctx, x, y, scale);
  if (showLegend.checked) drawLegend(ctx, x, y);
}

/** Warmer where the bottom of a box has been more often. */
function drawHeat(ctx: CanvasRenderingContext2D, x: number, y: number, scale: number) {
  const frames = current?.frames ?? [];
  const radius = Math.max(6, (current!.width * scale) / 40);
  const strength = Math.max(0.02, Math.min(0.35, 12 / Math.max(1, frames.length)));
  for (const frame of frames) {
    for (const d of visible(frame.detections)) {
      const px = x + ((d.box[0] + d.box[2]) / 2) * scale;
      const py = y + d.box[3] * scale;
      const glow = ctx.createRadialGradient(px, py, 0, px, py, radius);
      glow.addColorStop(0, `rgba(255, 90, 0, ${strength})`);
      glow.addColorStop(1, "rgba(255, 90, 0, 0)");
      ctx.fillStyle = glow;
      ctx.fillRect(px - radius, py - radius, radius * 2, radius * 2);
    }
  }
}

/** The shape being drawn, in media pixels. */
let drawing: { kind: "zone" | "line" | "box"; points: api.Point[]; pointer?: api.Point } | null = null;

function drawAreas(ctx: CanvasRenderingContext2D, x: number, y: number, scale: number) {
  const path = (points: api.Point[], close: boolean) => {
    ctx.beginPath();
    points.forEach(([px, py], i) => (i ? ctx.lineTo(x + px * scale, y + py * scale) : ctx.moveTo(x + px * scale, y + py * scale)));
    if (close) ctx.closePath();
  };
  ctx.lineWidth = 2 / view.zoom;
  const { zone, line } = current?.areas ?? {};
  if (zone) {
    path(zone, true);
    ctx.fillStyle = "rgba(77, 163, 255, 0.18)";
    ctx.fill();
    ctx.strokeStyle = "#4da3ff";
    ctx.stroke();
  }
  if (line) {
    path(line, false);
    ctx.strokeStyle = "#ffd24d";
    ctx.stroke();
    // Which way counts as forward.
    const [a, b] = line;
    const length = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    const middle = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    ctx.fillStyle = "#ffd24d";
    ctx.fillText("forward →", x + middle[0] * scale - ((b[1] - a[1]) / length) * 34 - 24, y + middle[1] * scale + ((b[0] - a[0]) / length) * 18);
  }
  if (drawing) {
    path(drawing.pointer ? [...drawing.points, drawing.pointer] : drawing.points, false);
    ctx.strokeStyle = "#fff";
    ctx.stroke();
  }
}

let areasAsked = 0;

async function renderAreas() {
  const item = current;
  const areas = item?.areas;
  $("clear-areas").hidden = !areas?.zone && !areas?.line;
  const asked = ++areasAsked;
  const box = $("area-stats");
  if (!item?.frames?.length || (!areas?.zone && !areas?.line))
    return box.replaceChildren(areas?.zone || areas?.line ? "Detect to count." : "");
  const shown = [...new Set(item.frames.flatMap((f) => f.detections.map((d) => label(d.class_id, item))))];
  const classes = shown.filter((name) => ![...hidden].some((id) => label(id, item) === name));
  if (!classes.length) return box.replaceChildren("Every class is hidden.");
  const stats = await api.areaStats(resultsOf(item), Number(threshold.value), classes, areas);
  if (asked !== areasAsked) return;
  const line = (text: string) => Object.assign(document.createElement("div"), { textContent: text });
  const rows: HTMLElement[] = [];
  if (stats.zone) {
    const z = stats.zone;
    rows.push(line(item.kind === "video" ? `Zone: ${z.visitors} visitors, most at once ${z.max_at_once}, average stay ${z.average_stay.toFixed(1)} s` : `Zone: ${z.max_at_once} inside`));
    if (item.kind === "video" && z.ranges.length) {
      const moments = document.createElement("div");
      moments.className = "exports";
      moments.append(
        ...z.ranges.slice(0, 30).map(([from]) => {
          const button = document.createElement("button");
          button.textContent = clockText(from);
          button.title = "Something is in the zone from here";
          button.onclick = () => (video.currentTime = from + 1e-3);
          return button;
        }),
      );
      rows.push(moments);
    }
  }
  if (stats.line) {
    const counts = (side: Record<string, number>) => Object.entries(side).map(([name, n]) => `${name} ${n}`).join(", ") || "none";
    rows.push(line(`Line forward: ${counts(stats.line.forward)}`), line(`Line back: ${counts(stats.line.backward)}`));
  }
  box.replaceChildren(...rows);
}

/** Changes the boxes of the frame on screen, and saves. */
function editBoxes(change: (boxes: Detection[]) => unknown) {
  if (!current?.frames || busy) return;
  const i = current.kind === "image" ? 0 : frameIndex(current.frames, video.currentTime);
  const frame = current.frames[i];
  if (!frame) return;
  change(frame.detections);
  hover = -1;
  saveResults(current);
  refresh();
}

const addClass = $<HTMLSelectElement>("add-class");

function fillClassChoices() {
  const names = namesOf(current?.run?.model ?? chosenModel());
  for (const select of [addClass, $<HTMLSelectElement>("live-class")]) {
    const chosen = select.value;
    const list = select === addClass ? names : namesOf(chosenModel());
    const options = list.map((n, i) => new Option(n, String(i)));
    select.replaceChildren(...(select === addClass ? options : [new Option("(no alert)", ""), ...options]));
    if (chosen && Number(chosen) < list.length) select.value = chosen;
  }
}

function startDrawing(kind: "zone" | "line" | "box" | null) {
  if (kind && (!current || current.kind === "stream")) return;
  video.pause();
  drawing = kind ? { kind, points: [] } : null;
  $("stage").classList.toggle("drawing", !!drawing);
  if (drawing)
    status(
      {
        zone: "Click the corners of the zone, then double-click to finish. Esc cancels.",
        line: "Click the two ends of the line. Esc cancels.",
        box: "Click two opposite corners of the object. Esc cancels.",
      }[drawing.kind],
    );
  drawBoxes();
}

function finishDrawing() {
  if (!drawing || !current) return;
  const { kind, points } = drawing;
  if (kind === "box") {
    if (points.length !== 2) return;
    const [[ax, ay], [bx, by]] = points;
    const fit = (v: number, limit: number) => Math.min(limit, Math.max(0, v));
    const box: Detection["box"] = [fit(Math.min(ax, bx), current.width), fit(Math.min(ay, by), current.height), fit(Math.max(ax, bx), current.width), fit(Math.max(ay, by), current.height)];
    const added: Detection = { class_id: Number(addClass.value), score: 1, box };
    startDrawing(null);
    // Something can be labelled by hand before, or without, detecting.
    if (!current.frames && current.kind === "image") {
      current.frames = [{ time: 0, detections: [] }];
      current.run = { model: chosenModel(), device: "cpu", sampleFps: 0, partial: false };
    }
    if (!current.frames) return status("Detect the video first, then add boxes to its frames.", true);
    editBoxes((boxes) => boxes.push(added));
    return status("Box added");
  }
  if (kind === "line" && points.length === 2) current.areas = { ...current.areas, line: [points[0], points[1]] };
  else if (kind === "zone" && points.length >= 3) current.areas = { ...current.areas, zone: points };
  else return;
  startDrawing(null);
  status("Counts use the bottom of each box, so draw on the ground.");
  saveLibrary();
  refresh();
}

/** The same corner panel the exports get. */
function drawLegend(ctx: CanvasRenderingContext2D, x: number, y: number) {
  const counts = new Map<number, number>();
  for (const d of currentDetections()) counts.set(d.class_id, (counts.get(d.class_id) ?? 0) + 1);
  if (!counts.size) return;
  const rows = [...counts].sort((a, b) => b[1] - a[1] || a[0] - b[0]).map(([id, n]) => [id, `${label(id)} ${n}`] as const);
  const width = Math.max(...rows.map(([, text]) => ctx.measureText(text).width)) + 30;
  ctx.fillStyle = "rgba(0, 0, 0, 0.72)";
  ctx.fillRect(x + 8, y + 8, width, rows.length * 16 + 8);
  rows.forEach(([id, text], i) => {
    ctx.fillStyle = color(id);
    ctx.fillRect(x + 14, y + 16 + i * 16, 8, 8);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x + 28, y + 20 + i * 16);
  });
}

function drawTimeline() {
  if (!current || current.kind !== "video") return;
  const ctx = fitCanvas(timeline);
  const w = timeline.clientWidth;
  const h = timeline.clientHeight;
  const duration = current.duration || video.duration || 1;
  const counts = (current.frames ?? []).map((f) => visible(f.detections).length);
  const max = counts.reduce((a, b) => Math.max(a, b), 1);
  counts.forEach((_, i) => {
    const t = current!.frames![i].time;
    const next = current!.frames![i + 1]?.time ?? Math.min(duration, t + (t - (current!.frames![i - 1]?.time ?? 0)));
    // Stacked by class, in the classes' colours.
    let bottom = h;
    for (const d of visible(current!.frames![i].detections).sort((a, b) => a.class_id - b.class_id)) {
      const step = (h - 4) / max;
      bottom -= step;
      ctx.fillStyle = color(d.class_id);
      ctx.fillRect((t / duration) * w, bottom, Math.max(1, ((next - t) / duration) * w), step + 0.5);
    }
  });
  ctx.fillStyle = "#fff";
  ctx.fillRect((video.currentTime / duration) * w - 1, 0, 2, h);
  $("clock").textContent = `${clockText(video.currentTime)} / ${clockText(duration)}`;
}

// ---------- side panels ----------

interface Elsewhere {
  classId: number;
  track: number;
  times: number[];
}
let elsewhereShown = "";

/** Tracked objects that are in the video but not in the frame on screen. */
function renderElsewhere(shown: Detection[]) {
  const here = new Set(shown.map((d) => d.track_id));
  const tracks = new Map<number, Elsewhere>();
  const frames = current?.kind === "video" ? (current.frames ?? []) : [];
  for (const frame of frames) {
    for (const d of visible(frame.detections)) {
      if (d.track_id === undefined || here.has(d.track_id)) continue;
      const track = tracks.get(d.track_id) ?? { classId: d.class_id, track: d.track_id, times: [] };
      track.times.push(frame.time);
      tracks.set(d.track_id, track);
    }
  }
  // As for the totals, something seen in under three frames is usually a false detection.
  const list = [...tracks.values()].filter((t) => t.times.length >= Math.min(3, frames.length)).sort((a, b) => a.track - b.track);
  const now = video.currentTime;
  const target = (t: Elsewhere) => t.times.find((time) => time > now) ?? t.times[t.times.length - 1];
  // Rebuilt only when it changes, so it can be clicked while the video plays.
  const signature = `${current?.id}|${list.map((t) => `${t.track}@${target(t)}`).join()}`;
  if (signature === elsewhereShown) return;
  elsewhereShown = signature;
  $("elsewhere-title").hidden = !list.length;
  $("elsewhere-title").textContent = `Not in this frame (${list.length})`;
  $("elsewhere").replaceChildren(
    ...list.map((t) => {
      const li = document.createElement("li");
      const swatch = document.createElement("i");
      swatch.style.background = color(t.classId);
      const name = document.createElement("span");
      name.textContent = `${label(t.classId)} #${t.track}`;
      const when = document.createElement("small");
      when.textContent = clockText(target(t));
      li.title = "Go to where it is on screen";
      li.append(swatch, name, when);
      li.onclick = () => {
        video.pause();
        video.currentTime = target(t) + 1e-3;
      };
      return li;
    }),
  );
}

function renderList() {
  const dets = currentDetections();
  $("list-title").textContent = current?.kind === "video" ? `In this frame (${dets.length})` : `Objects (${dets.length})`;
  renderElsewhere(dets);
  $("detections").replaceChildren(
    ...dets.map((d, i) => {
      const li = document.createElement("li");
      const swatch = document.createElement("i");
      swatch.style.background = color(d.class_id);
      const name = document.createElement("span");
      name.textContent = label(d.class_id) + number(d);
      const score = document.createElement("small");
      score.textContent = `${(d.score * 100).toFixed(0)}%`;
      li.title = `box ${d.box.map(Math.round).join(", ")}`;
      const remove = document.createElement("button");
      remove.textContent = "×";
      remove.title = "Delete this box (a wrong detection)";
      remove.disabled = busy;
      remove.onclick = () => editBoxes((boxes) => boxes.splice(boxes.indexOf(d), 1));
      li.append(swatch, name, score, remove);
      li.onmouseenter = () => { hover = i; drawBoxes(); };
      li.onmouseleave = () => { hover = -1; drawBoxes(); };
      return li;
    }),
  );
}

/** Distinct tracked objects per class. One seen in under three frames is usually a false detection. */
function uniqueCounts(frames: Frame[]): Map<number, number> {
  const seen = new Map<string, { classId: number; frames: number }>();
  for (const frame of frames) {
    for (const d of frame.detections) {
      if (d.track_id === undefined || d.score < Number(threshold.value)) continue;
      const key = `${d.class_id}:${d.track_id}`;
      const track = seen.get(key) ?? { classId: d.class_id, frames: 0 };
      track.frames++;
      seen.set(key, track);
    }
  }
  const counts = new Map<number, number>();
  const needed = Math.min(3, frames.length);
  seen.forEach((t) => t.frames >= needed && counts.set(t.classId, (counts.get(t.classId) ?? 0) + 1));
  return counts;
}

/**
 * One chip per class found in the current file. The number is the most seen in any one frame;
 * video also shows how many different ones were tracked.
 */
function renderClasses() {
  const peak = new Map<number, number>();
  for (const frame of current?.frames ?? []) {
    const counts = new Map<number, number>();
    for (const d of frame.detections) {
      if (d.score < Number(threshold.value)) continue;
      counts.set(d.class_id, (counts.get(d.class_id) ?? 0) + 1);
    }
    counts.forEach((n, id) => peak.set(id, Math.max(n, peak.get(id) ?? 0)));
  }
  const unique = uniqueCounts(current?.frames ?? []);
  const video = current?.kind === "video";
  $("classes").replaceChildren(
    ...[...peak].sort((a, b) => b[1] - a[1]).map(([id, n]) => {
      const chip = document.createElement("button");
      chip.textContent = video ? `${label(id)} ${n} · ${unique.get(id) ?? 0} total` : `${label(id)} ${n}`;
      chip.style.borderLeftColor = color(id);
      chip.classList.toggle("off", hidden.has(id));
      chip.title = `${video ? "Most at once · different ones (estimate). " : ""}Click to show or hide. Double-click to show only this class.`;
      chip.onclick = (e) => {
        if (e.detail > 1) return;
        hidden.has(id) ? hidden.delete(id) : hidden.add(id);
        refresh();
      };
      chip.ondblclick = () => {
        hidden.clear();
        peak.forEach((_, other) => other !== id && hidden.add(other));
        refresh();
      };
      return chip;
    }),
  );
}

const findClass = $<HTMLSelectElement>("find-class");
const findCount = $<HTMLInputElement>("find-count");

/** Time ranges in which an item has at least the wanted number of the searched class. */
function findRanges(item: Item): [number, number][] {
  const ranges: [number, number][] = [];
  const wanted = Math.max(1, Number(findCount.value) || 1);
  let previous = false;
  for (const frame of item.frames ?? []) {
    const found =
      frame.detections.filter((d) => d.score >= Number(threshold.value) && label(d.class_id, item) === findClass.value).length >= wanted;
    if (found) {
      if (previous) ranges[ranges.length - 1][1] = frame.time;
      else ranges.push([frame.time, frame.time]);
    }
    previous = found;
  }
  return ranges;
}

function renderSearch() {
  const names = new Set<string>();
  for (const item of items) for (const f of item.frames ?? []) for (const d of f.detections) names.add(label(d.class_id, item));
  const chosen = findClass.value;
  findClass.replaceChildren(new Option("off", ""), ...[...names].sort().map((n) => new Option(n, n)));
  findClass.value = names.has(chosen) ? chosen : "";
  const results = $("find-results");
  $("find-actions").hidden = !findClass.value;
  $<HTMLButtonElement>("find-clips").disabled = busy || current?.kind !== "video" || current.missing || !findRanges(current).length;
  if (!findClass.value) return results.replaceChildren();
  const files = items.filter((i) => findRanges(i).length).length;
  const note = document.createElement("small");
  note.textContent = `${files} of ${items.length} files match.`;
  const moments = current?.kind === "video" ? findRanges(current) : [];
  results.replaceChildren(
    note,
    ...moments.map(([from, to]) => {
      const button = document.createElement("button");
      button.textContent = clockText(from) === clockText(to) ? clockText(from) : `${clockText(from)}–${clockText(to)}`;
      button.onclick = () => (video.currentTime = from + 1e-3);
      return button;
    }),
  );
}

function renderRange() {
  const range = current?.range;
  const text = (s: number | undefined, fallback: string) => (s === undefined ? fallback : clockText(s));
  $("range-text").textContent = range ? `${text(range.start, "start")}–${text(range.end, "end")}` : "whole video";
  $("range-clear").hidden = !range;
}

function setRange(edge: "start" | "end" | null) {
  if (!current || current.kind !== "video" || busy) return;
  if (!edge) current.range = undefined;
  else {
    const range: api.Range = { ...current.range, [edge]: Math.round(video.currentTime * 100) / 100 };
    // A start after the end (or the other way round) replaces the other one.
    if (range.start !== undefined && range.end !== undefined && range.end <= range.start)
      delete range[edge === "start" ? "end" : "start"];
    current.range = range;
  }
  renderRange();
  saveLibrary();
}

function chipFor(item: Item): NonNullable<Item["job"]> {
  if (item.job) return item.job;
  if (item.missing) return { text: "missing", kind: "warn" };
  if (item.kind === "stream") return { text: "stream", kind: "" };
  if (!item.frames) return { text: item.kind === "video" ? "video" : "image", kind: "" };
  return item.run?.partial ? { text: "stopped", kind: "warn" } : { text: "done", kind: "done" };
}

function setJob(item: Item, job?: Item["job"]) {
  item.job = job;
  renderQueue();
}

/** Runs `task` with the item's chip showing it, and leaves "failed" there if it throws. */
async function tracked(item: Item, text: string, task: () => Promise<void>) {
  setJob(item, { text, kind: "busy" });
  try {
    await task();
    setJob(item);
  } catch (e) {
    setJob(item, { text: "failed", kind: "failed" });
    throw e;
  }
}

function renderQueue() {
  $("queue").replaceChildren(
    ...items.map((item) => {
      const li = document.createElement("li");
      li.classList.toggle("active", item === current);
      li.classList.toggle("nomatch", !!findClass.value && findRanges(item).length === 0);
      li.title = withoutLogin(item.path);
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = item.name;
      const state = document.createElement("small");
      const chip = chipFor(item);
      state.className = `chip ${chip.kind}`;
      state.textContent = chip.text;
      const remove = document.createElement("button");
      remove.textContent = "×";
      remove.title = "Remove from list";
      remove.disabled = busy;
      remove.onclick = (e) => {
        e.stopPropagation();
        items.splice(items.indexOf(item), 1);
        persist(() => api.storeDelete(item.id));
        if (item === current) select(items[0] ?? null);
        else renderQueue();
        saveLibrary();
        updateButtons();
      };
      li.onclick = async () => {
        if (watching) return status("Press Cancel to stop the live view first.");
        // The drive may have been reconnected since.
        if (item.missing && !(await reopen(item))) {
          item.frames = null;
          persist(() => api.storeDelete(item.id));
        }
        select(item);
      };
      li.append(name, state, remove);
      return li;
    }),
  );
}

function updateButtons() {
  const ready = !!current && !current.missing && !busy && !!modelSelect.value;
  $<HTMLButtonElement>("detect").disabled = !ready || (current?.kind !== "image" && !ffmpeg);
  $("detect").textContent = current?.kind === "stream" ? "Watch live…" : "Detect";
  $<HTMLButtonElement>("detect-all").disabled = !ready || items.length < 2;
  const hasResults = !!current?.frames?.length && !busy;
  for (const id of ["export-media", "export-json", "export-csv"]) $<HTMLButtonElement>(id).disabled = !hasResults;
  if (current?.missing) $<HTMLButtonElement>("export-media").disabled = true;
  for (const select of [modelSelect, deviceSelect, rateSelect, slicesSelect, skipStill, $<HTMLInputElement>("find-text")]) select.disabled = busy;
  $<HTMLButtonElement>("import").disabled = $<HTMLButtonElement>("train").disabled = busy;
  $("cancel").hidden = !busy;
  $("pause").hidden = !busy || !items.some((i) => i.run?.partial && i.job);
}

function refresh() {
  fillClassChoices();
  renderSearch();
  renderQueue();
  renderRange();
  renderClasses();
  void renderAreas().catch((e) => status(String(e), true));
  renderList();
  drawBoxes();
  drawTimeline();
}

// ---------- remembered between launches ----------

/** What is saved for each file. Results are stored apart, and only rewritten when they change. */
type Saved = Pick<Item, "kind" | "width" | "height" | "duration" | "fps" | "id" | "stamp" | "path" | "name" | "range" | "areas">;
interface Library {
  items: Saved[];
  current: string | null;
  settings: { model: string; device: string; rate: string; threshold: string; labels: boolean; slices?: string; skipStill?: boolean; legend?: boolean; find?: string; alert?: { kind: string; count: string; notify: boolean; webhook: string } };
}

let writing: Promise<unknown> = Promise.resolve();
/** Saves happen one at a time and in order. */
function persist(write: () => Promise<unknown>) {
  writing = writing.then(write).catch((e) => status(`Could not save your list: ${e}`, true));
}

/** Off until the saved list has been read, so it cannot be overwritten by an empty one. */
let restored = false;

const savedEntry = ({ id, stamp, path, name, range, areas, kind, width, height, duration, fps }: Item): Saved => ({
  id, stamp, path, name, range, areas, kind, width, height, duration, fps,
});

function saveLibrary() {
  if (!restored) return;
  const library: Library = {
    items: items.map(savedEntry),
    current: current?.id ?? null,
    settings: {
      model: modelSelect.value,
      device: deviceSelect.value,
      rate: rateSelect.value,
      threshold: threshold.value,
      labels: showLabels.checked,
      slices: slicesSelect.value,
      skipStill: skipStill.checked,
      legend: showLegend.checked,
      find: $<HTMLInputElement>("find-text").value,
      alert: {
        kind: $<HTMLSelectElement>("live-class").value,
        count: $<HTMLInputElement>("live-count").value,
        notify: $<HTMLInputElement>("live-notify").checked,
        webhook: $<HTMLInputElement>("live-webhook").value.trim(),
      },
    },
  };
  persist(() => api.storeWrite("library", JSON.stringify(library)));
}

function saveResults(item: Item) {
  if (!restored || !items.includes(item)) return;
  const text = JSON.stringify({ frames: item.frames, run: item.run });
  persist(() => api.storeWrite(item.id, text));
}

/** Opens a saved file again. Returns false if the file has changed since its results were made. */
async function reopen(item: Item): Promise<boolean> {
  if (item.kind === "stream") return true;
  try {
    const stamp = await api.fileStamp(item.path);
    const unchanged = stamp === item.stamp;
    Object.assign(item, await api.openMedia(item.path), { stamp, missing: false, previewed: false, src: convertFileSrc(item.path) });
    if (extension(item.path).startsWith("tif")) await usePreview(item);
    return unchanged;
  } catch {
    item.missing = true;
    return true;
  }
}

async function restore() {
  const text = await api.storeRead("library");
  if (text) {
    const { items: saved, current: last, settings } = JSON.parse(text) as Library;
    if (models.some((m) => m.id === settings.model)) modelSelect.value = settings.model;
    $<HTMLInputElement>("find-text").value = settings.find ?? "";
    $("find-wrap").hidden = !isOpen(modelSelect.value);
    deviceSelect.value = settings.device;
    rateSelect.value = settings.rate;
    threshold.value = settings.threshold;
    $("threshold-out").textContent = Number(settings.threshold).toFixed(2);
    showLabels.checked = settings.labels;
    slicesSelect.value = settings.slices ?? "0";
    skipStill.checked = !!settings.skipStill;
    showLegend.checked = !!settings.legend;
    if (settings.alert) {
      fillClassChoices();
      $<HTMLSelectElement>("live-class").value = settings.alert.kind;
      $<HTMLInputElement>("live-count").value = settings.alert.count;
      $<HTMLInputElement>("live-notify").checked = settings.alert.notify;
      $<HTMLInputElement>("live-webhook").value = settings.alert.webhook;
    }
    const changed: string[] = [];
    for (const entry of saved) {
      const item: Item = { ...entry, src: "", previewed: false, missing: false, frames: null };
      const unchanged = await reopen(item);
      try {
        const results = unchanged ? await api.storeRead(item.id) : null;
        if (results) Object.assign(item, JSON.parse(results));
      } catch (e) {
        console.error(`saved results for ${item.path}: ${e}`);
      }
      if (!unchanged) {
        changed.push(item.name);
        persist(() => api.storeDelete(item.id));
      }
      items.push(item);
    }
    restored = true;
    select(items.find((i) => i.id === last) ?? items[0] ?? null);
    if (changed.length) {
      saveLibrary();
      status(`Changed since last time, so detect again: ${changed.join(", ")}`, true);
    }
  }
  restored = true;
}

// ---------- projects ----------

interface Project {
  spotterProject: 1;
  items: (Saved & Partial<Pick<Item, "frames" | "run">>)[];
}

const PROJECT_FILTER = [{ name: "Spotter project", extensions: ["spotter"] }];

async function saveProject() {
  const out = await save({ defaultPath: "project.spotter", filters: PROJECT_FILTER });
  if (!out) return;
  const project: Project = { spotterProject: 1, items: items.map((i) => ({ ...savedEntry(i), frames: i.frames, run: i.run })) };
  try {
    await api.saveText(out, JSON.stringify(project));
    status(`Saved ${out}`);
  } catch (e) {
    status(String(e), true);
  }
}

async function openProject() {
  if (busy) return;
  const path = await open({ filters: PROJECT_FILTER });
  if (!path) return;
  try {
    const project = JSON.parse(await api.readProject(path)) as Project;
    if (project.spotterProject !== 1 || !Array.isArray(project.items)) throw "not a Spotter project";
    if (items.length && !(await ask("Replace the current file list with this project? Save it as a project first if you want to keep its results.", { title: "Open project" })))
      return;
    for (const old of items.splice(0)) persist(() => api.storeDelete(old.id));
    for (const { frames, run, ...entry } of project.items) {
      // A fresh id: it names a file in the app's own storage.
      const item: Item = { ...entry, id: crypto.randomUUID(), src: "", previewed: false, missing: false, frames: null };
      if (await reopen(item)) Object.assign(item, { frames: frames ?? null, run });
      items.push(item);
      saveResults(item);
    }
    select(items[0] ?? null);
    saveLibrary();
  } catch (e) {
    status(`Could not open the project: ${e}`, true);
  }
}

// ---------- files ----------

function select(item: Item | null) {
  if (item !== current) Object.assign(view, { zoom: 1, x: 0, y: 0 }), ($("view").style.transform = "");
  drawing = null;
  $("stage").classList.remove("drawing");
  current = item;
  saveLibrary();
  hover = -1;
  hidden.clear();
  video.pause();
  $("empty").hidden = !!item;
  image.hidden = item?.kind !== "image" || item.missing;
  video.hidden = item?.kind !== "video" || item.missing;
  $("transport").hidden = item?.kind !== "video";
  if (item?.kind === "image" && !item.missing) image.src = item.src;
  if (item?.kind === "video" && !item.missing) video.src = item.src;
  else video.removeAttribute("src");
  if (item?.kind === "stream") status(`${item.name}: press Watch live to connect.`);
  else if (item) status(`${item.name}: ${item.width}×${item.height}${item.kind === "video" ? `, ${clockText(item.duration)}, ${item.fps.toFixed(1)} fps` : ""}`);
  if (item?.missing) status(`File not found: ${item.path}. It stays in the list until you remove it.`, true);
  renderQueue();
  updateButtons();
  refresh();
}

async function addFiles(paths: string[]) {
  await ready;
  paths = await api.expandPaths(paths);
  let first: Item | null = null;
  const problems: string[] = [];
  for (const path of paths) {
    const existing = items.find((i) => i.path === path);
    if (existing) { first ??= existing; continue; }
    if (![...IMAGE_EXT, ...VIDEO_EXT].includes(extension(path))) {
      problems.push(`${baseName(path)}: unsupported file type`);
      continue;
    }
    try {
      const info = await api.openMedia(path);
      const item: Item = {
        ...info, path, name: baseName(path), src: convertFileSrc(path), previewed: false, frames: null,
        id: crypto.randomUUID(), stamp: await api.fileStamp(path), missing: false,
      };
      // The webview cannot decode TIFF, so convert it up front.
      if (extension(path).startsWith("tif")) await usePreview(item);
      items.push(item);
      first ??= item;
    } catch (e) {
      problems.push(`${baseName(path)}: ${e}`);
    }
  }
  if (first && !busy) select(first);
  else renderQueue();
  saveLibrary();
  if (problems.length) status(problems.join(" · "), true);
}

/** Puts a stream address in the list, where it stays like a file. Returns its entry. */
async function addStream(address: string): Promise<Item> {
  await ready;
  let item = items.find((i) => i.path === address);
  if (!item) {
    item = {
      kind: "stream", path: address, name: withoutLogin(address).replace(/^webcam:/i, ""),
      width: 0, height: 0, duration: 0, fps: 0,
      id: crypto.randomUUID(), stamp: "", missing: false, src: "", previewed: false, frames: null,
    };
    items.push(item);
  }
  return item;
}

async function usePreview(item: Item) {
  item.previewed = true;
  item.src = convertFileSrc(await api.makePreview(item.path));
}

/** Formats the webview cannot play (HEVC, AVI, many MKV) get an H.264 copy for viewing only. */
async function onMediaError(element: HTMLImageElement | HTMLVideoElement) {
  const item = current;
  if (!item || element.hidden || item.previewed) return;
  try {
    status(`Converting ${item.name} so it can be shown here…`);
    await usePreview(item);
    if (current === item) select(item);
  } catch (e) {
    status(`Could not preview ${item.name}: ${e}`, true);
  }
}

async function pickFiles() {
  const picked = await open({
    multiple: true,
    filters: [{ name: "Images and videos", extensions: [...IMAGE_EXT, ...VIDEO_EXT] }],
  });
  if (picked) await addFiles(picked);
}

// ---------- detection ----------

const detect = (item: Item) => tracked(item, "analysing", () => analyse(item));

async function analyse(item: Item) {
  const model = chosenModel();
  const device = deviceSelect.value as Device;
  if (item.kind === "image") {
    status(`Detecting ${item.name}…`);
    const result = await api.detectImage(item.path, model, device, Number(slicesSelect.value));
    item.frames = [{ time: 0, detections: result.detections }];
    item.run = { model, device: result.device, sampleFps: 0, partial: false };
    const fallback = device === "gpu" && result.device === "cpu" ? " (GPU unavailable, used CPU)" : "";
    status(`${item.name}: ${visible(result.detections).length} objects in ${result.ms.toFixed(0)} ms${fallback}`);
    saveResults(item);
    return;
  }

  const sampleFps = Number(rateSelect.value);
  const rate = sampleFps || item.fps;
  const range = { ...item.range };
  const total = Math.max(1, Math.round(((range.end ?? item.duration) - (range.start ?? 0)) * rate));
  item.frames = [];
  item.run = { model, device, sampleFps, partial: true };
  progress.hidden = false;
  progress.value = 0;
  renderQueue();
  updateButtons();
  const started = performance.now();
  let lastPaint = 0;
  const summary = await api.detectVideo(item.path, model, device, sampleFps, range, { slices: Number(slicesSelect.value), skipStill: skipStill.checked }, (frame) => {
    item.frames!.push(frame);
    const done = item.frames!.length;
    progress.value = Math.min(1, done / total);
    const percent = `${Math.min(99, Math.floor((done / total) * 100))}%`;
    if (item.job?.text !== percent) setJob(item, { text: percent, kind: "busy" });
    const elapsed = (performance.now() - started) / 1000;
    status(`Analysing ${item.name}: frame ${done} of ~${total}, about ${clockText(Math.max(0, total - done) * (elapsed / done))} left`);
    if (current === item && performance.now() - lastPaint > 400) {
      lastPaint = performance.now();
      renderClasses();
      drawTimeline();
      if (video.paused) { renderList(); drawBoxes(); }
    }
  });
  item.run = { model, device: summary.device, sampleFps, partial: summary.cancelled };
  progress.hidden = true;
  saveResults(item);
  status(
    `${item.name}: ${summary.cancelled ? "stopped after" : "analysed"} ${item.frames.length} frames at ${summary.ms_per_frame.toFixed(0)} ms each on ${summary.device.toUpperCase()}`,
  );
}

/** Runs one long task with the controls locked. */
async function job(task: () => Promise<void>) {
  if (busy) return;
  busy = true;
  cancelled = false;
  $("pause").textContent = "Pause";
  updateButtons();
  renderQueue();
  try {
    await task();
  } catch (e) {
    status(String(e), true);
  } finally {
    // Anything cancelled before its turn is no longer waiting.
    for (const item of items) if (item.job && item.job.kind !== "failed") item.job = undefined;
    busy = false;
    progress.hidden = true;
    updateButtons();
    renderQueue();
    refresh();
  }
}

// ---------- live ----------

/** The newest live frame's boxes; null when not live. */
let live: api.LiveFrame | null = null;
/** From connecting until stopped. */
let watching = false;

function drawLive() {
  if (!live) return;
  const ctx = fitCanvas(overlay);
  const scale = Math.min(overlay.clientWidth / live.width, overlay.clientHeight / live.height);
  const x = (overlay.clientWidth - live.width * scale) / 2;
  const y = (overlay.clientHeight - live.height * scale) / 2;
  ctx.font = "12px 'Segoe UI', sans-serif";
  ctx.textBaseline = "middle";
  const names = namesOf(chosenModel());
  for (const d of visible(live.detections)) {
    const [x1, y1, x2, y2] = d.box;
    ctx.strokeStyle = ctx.fillStyle = color(d.class_id);
    ctx.lineWidth = 2;
    ctx.strokeRect(x + x1 * scale, y + y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale);
    const text = `${names[d.class_id] ?? d.class_id}${number(d)} ${Math.round(d.score * 100)}%`;
    const top = Math.max(y, y + y1 * scale - 17);
    ctx.fillRect(x + x1 * scale - 1, top, ctx.measureText(text).width + 10, 17);
    ctx.fillStyle = "#000";
    ctx.fillText(text, x + x1 * scale + 4, top + 9);
  }
}

function beep() {
  const audio = new AudioContext();
  const tone = audio.createOscillator();
  tone.connect(audio.destination);
  tone.frequency.value = 880;
  tone.start();
  tone.stop(audio.currentTime + 0.25);
  tone.onended = () => void audio.close();
}

/** Least time between two notifications or webhook posts. */
const ALERT_PAUSE_MS = 30_000;

async function startLive(source: string) {
  const notify = $<HTMLInputElement>("live-notify").checked;
  const webhook = $<HTMLInputElement>("live-webhook").value.trim();
  const alertClass = $<HTMLSelectElement>("live-class").value;
  const wanted = Math.max(1, Number($<HTMLInputElement>("live-count").value) || 1);
  if ((notify || webhook) && alertClass === "") return status("Choose what to alert on, next to “Alert when at least”.", true);
  if (notify && !(await isPermissionGranted()) && (await requestPermission()) !== "granted")
    return status("Windows is not allowing notifications from Spotter.", true);
  let record: string | null = null;
  if ($<HTMLInputElement>("live-record").checked) {
    record = await save({ defaultPath: "recording.mkv", filters: [{ name: "Video", extensions: ["mkv", "ts"] }] });
    if (!record) return;
  }
  const before = current;
  const model = chosenModel();
  select(null);
  $("empty").hidden = true;
  image.hidden = false;
  let alerting = false;
  let lastSent = -Infinity;
  let problem = "";
  watching = true;
  await job(async () => {
    status("Connecting…");
    try {
      await api.detectLive(source, model, deviceSelect.value as Device, record, (frame) => {
        live = frame;
        image.src = frame.picture;
        drawLive();
        const found = visible(frame.detections);
        $("list-title").textContent = `Live objects (${found.length})`;
        const match = alertClass !== "" && found.filter((d) => d.class_id === Number(alertClass)).length >= wanted;
        const name = namesOf(model)[Number(alertClass)];
        if (match && !alerting) {
          beep();
          if (performance.now() - lastSent >= ALERT_PAUSE_MS) {
            lastSent = performance.now();
            const text = `Spotter: ${name} seen (${found.filter((d) => d.class_id === Number(alertClass)).length})`;
            if (notify) sendNotification({ title: "Spotter", body: `${text} · ${withoutLogin(source)}` });
            if (webhook)
              api.sendWebhook(webhook, text, source, found.map((d) => ({ label: namesOf(model)[d.class_id], score: d.score, box: d.box })))
                .then(() => (problem = ""), (e) => (problem = ` ${e}`));
          }
        }
        alerting = match;
        status(`${match ? `ALERT: ${name} · ` : ""}Live ${clockText(frame.time)} · ${found.length} objects. Press Cancel to stop.${problem}`, match || !!problem);
      });
      status(record ? `Stopped. Recorded to ${record}` : "Stopped");
    } finally {
      live = null;
      image.removeAttribute("src");
      const message = $("status").textContent ?? "";
      select(before ?? items[0] ?? null);
      // Keep "Stopped", and the recording's whereabouts, on screen.
      status(message + problem, !!problem);
    }
  });
  watching = false;
}

async function openLive(address?: string) {
  if (busy || !readyToDetect()) return;
  fillClassChoices();
  const dialog = $<HTMLDialogElement>("live-dialog");
  const input = $<HTMLInputElement>("live-source");
  if (address !== undefined) input.value = address;
  dialog.returnValue = "";
  dialog.showModal();
  void api.cameras().then((names) => $("live-cameras").replaceChildren(...names.map((n) => new Option(n, `webcam:${n}`))));
  dialog.onclose = async () => {
    const source = input.value.trim();
    const choice = dialog.returnValue;
    saveLibrary();
    if (!choice || !source) return;
    const item = STREAM_ADDRESS.test(source) ? await addStream(source) : null;
    if (item) select(item);
    if (choice === "start") void startLive(source);
    else if (!item) status("Only stream addresses and webcams can be added here. Use Open files for a file.", true);
  };
}

// ---------- export ----------

function exportedFrames(item: Item): Frame[] {
  return item.frames!.map((f) => ({ time: f.time, detections: visible(f.detections) }));
}

type Format = "media" | "json" | "csv";

function dataText(item: Item, format: "json" | "csv"): string {
  const frames = exportedFrames(item);
  if (format === "json") {
    return JSON.stringify(
      {
        source: item.path,
        width: item.width,
        height: item.height,
        ...item.run,
        threshold: Number(threshold.value),
        box_format: "x1,y1,x2,y2 pixels",
        frames: frames.map((f) => ({
          time: f.time,
          detections: f.detections.map((d) => ({ label: label(d.class_id, item), ...d })),
        })),
      },
      null,
      2,
    );
  }
  const tracked = item.kind === "video";
  const rows = frames.flatMap((f) =>
    f.detections.map((d) =>
      [f.time.toFixed(3), label(d.class_id, item), d.score.toFixed(4), ...d.box.map((v) => v.toFixed(1)), ...(tracked ? [d.track_id ?? ""] : [])].join(","),
    ),
  );
  return [`time_s,label,score,x1,y1,x2,y2${tracked ? ",track_id" : ""}`, ...rows].join("\r\n");
}

/** Writes one file's export. Returns false if cancelled. */
async function writeExport(item: Item, format: Format, out: string): Promise<boolean> {
  let done = true;
  await tracked(item, "exporting", async () => void (done = await runExport(item, format, out)));
  return done;
}

async function runExport(item: Item, format: Format, out: string): Promise<boolean> {
  status(`Writing ${baseName(out)}…`);
  if (format !== "media") await api.saveText(out, dataText(item, format));
  else if (item.kind === "image")
    await api.exportImage(item.path, out, item.run!.model, exportedFrames(item)[0].detections, showLabels.checked, showLegend.checked, blur.checked);
  else {
    progress.hidden = false;
    progress.value = 0;
    return api.exportVideo(item.path, out, item.run!.model, exportedFrames(item), showLabels.checked, showLegend.checked, blur.checked, (f) => {
      progress.value = f;
      const percent = `export ${Math.floor(f * 100)}%`;
      if (item.job?.text !== percent) setJob(item, { text: percent, kind: "busy" });
    });
  }
  return true;
}

const exportName = (item: Item, format: Format): [string, string] =>
  format === "media" ? [`${stem(item.path)}_${blur.checked ? "blurred" : "detected"}`, item.kind === "image" ? "png" : "mp4"] : [`${stem(item.path)}_detections`, format];

async function exportOne(format: Format) {
  const item = current!;
  const [name, ext] = exportName(item, format);
  const out = await save({
    defaultPath: `${name}.${ext}`,
    filters: [{ name: ext.toUpperCase(), extensions: ext === "png" ? ["png", "jpg"] : [ext] }],
  });
  if (!out) return;
  await job(async () => {
    status((await writeExport(item, format, out)) ? `Saved ${out}` : "Export cancelled");
  });
}

/** Exports every analysed file into one folder, without replacing anything there. */
async function exportAll(format: Format) {
  const folder = await open({ directory: true });
  if (!folder) return;
  await job(async () => {
    let written = 0;
    const problems: string[] = [];
    for (const item of items) {
      if (cancelled) break;
      if (!item.frames?.length || (format === "media" && item.missing)) continue;
      try {
        if (await writeExport(item, format, await api.freePath(folder, ...exportName(item, format)))) written++;
      } catch (e) {
        problems.push(`${item.name}: ${e}`);
      }
    }
    status([`Saved ${written} files to ${folder}`, ...problems].join(" · "), problems.length > 0);
  });
}

const exportAs = (format: Format) => ($<HTMLInputElement>("export-all").checked ? exportAll(format) : exportOne(format));

/** An item's results in the form the library writes and reads. */
const resultsOf = (item: Item) => JSON.parse(dataText(item, "json"));

async function saveClips() {
  const item = current!;
  const folder = await open({ directory: true });
  if (!folder) return;
  await job(() =>
    tracked(item, "clips", async () => {
      status("Saving clips…");
      // The library matches names against these, so they come from the same model list.
      const count = await api.exportClips(resultsOf(item), [findClass.value], Number(threshold.value), Number(findCount.value) || 1, folder);
      status(`Saved ${count} clips to ${folder}`);
    }),
  );
}

async function sortFiles(remove: boolean) {
  const matching = items.filter((i) => !i.missing && findRanges(i).length);
  const folder = await open({ directory: true });
  if (!folder || !matching.length) return;
  if (remove && !(await ask(`Move ${matching.length} files into ${folder}?`, { title: "Move files" }))) return;
  await job(async () => {
    let done = 0;
    const problems: string[] = [];
    for (const item of matching) {
      try {
        // The video element may still hold the file open.
        if (remove && item === current) video.removeAttribute("src"), video.load();
        const path = await api.transferFile(item.path, folder, remove);
        done++;
        if (remove) {
          Object.assign(item, { path, name: baseName(path), stamp: await api.fileStamp(path) });
          await reopen(item);
        }
      } catch (e) {
        problems.push(`${item.name}: ${e}`);
      }
    }
    if (remove) {
      select(current);
      saveLibrary();
    }
    status([`${remove ? "Moved" : "Copied"} ${done} files to ${folder}`, ...problems].join(" · "), problems.length > 0);
  });
}

async function saveDataset(format: string) {
  const analysed = items.filter((i) => i.frames?.length && !i.missing);
  if (!format || busy) return;
  if (!analysed.length) return status("Detect something first", true);
  const folder = await open({ directory: true, title: "Choose an empty folder" });
  if (!folder) return;
  await job(async () => {
    status("Writing training data…");
    const count = await api.exportDataset(analysed.map(resultsOf), format, folder);
    status(`Saved ${count} pictures to ${folder}. Check the boxes before training on them.`);
  });
}

// ---------- wiring ----------

function fillModels(list: api.Model[], selected?: string) {
  models = list;
  modelSelect.replaceChildren(...models.map((m) => new Option(m.name, m.id)));
  // Unless told otherwise, start on the most accurate built-in model.
  const best = ["x", "l", "m", "s"].map((size) => `rtdetrv2-${size}`).find((id) => models.some((m) => m.id === id));
  const choice = selected ?? best;
  if (choice) modelSelect.value = choice;
}

function stepFrame(direction: 1 | -1) {
  if (!current?.frames?.length) return;
  video.pause();
  const i = frameIndex(current.frames, video.currentTime);
  const next = current.frames[Math.max(0, Math.min(current.frames.length - 1, i + direction))];
  // nudge past the boundary so the seek lands inside the wanted frame
  video.currentTime = next.time + 1e-3;
}

const togglePlay = () => (video.paused ? void video.play() : video.pause());

$("open").onclick = pickFiles;
$("detect").onclick = () => (current?.kind === "stream" ? openLive(current.path) : readyToDetect() && job(() => detect(current!)));
$("detect-all").onclick = () =>
  readyToDetect() && job(async () => {
    for (const item of items) if (!item.missing && item.kind !== "stream" && (item.kind === "image" || ffmpeg)) item.job = { text: "queued", kind: "" };
    renderQueue();
    for (const item of [...items]) {
      if (cancelled) break;
      if (item.missing || item.kind === "stream" || (item.kind === "video" && !ffmpeg)) continue;
      select(item);
      await detect(item);
      refresh();
    }
  });
$("cancel").onclick = () => { cancelled = true; void api.cancelJob(); };
$("import").onclick = async () => {
  const path = await open({ filters: [{ name: "ONNX model", extensions: ["onnx"] }] });
  if (!path) return;
  try {
    const model = await api.importModel(path);
    fillModels((await api.appInfo()).models, model.id);
    saveLibrary();
    updateButtons();
    status(`Added model ${model.name}`);
  } catch (e) {
    status(String(e), true);
  }
};
let trainFolder = "";
$("train").onclick = async () => {
  if (busy) return;
  try {
    const tools = await api.trainTools();
    $("train-note").textContent =
      (tools.gpu ? "Will use your NVIDIA graphics card." : "No NVIDIA graphics card found, so this uses the processor. Expect an hour or more.") +
      (tools.installed ? "" : ` The first time also downloads about ${tools.download_gb} GB of training tools.`);
    $<HTMLDialogElement>("train-dialog").showModal();
  } catch (e) {
    status(String(e), true);
  }
};
$("train-folder").onclick = async () => {
  const folder = await open({ directory: true, title: "Choose a COCO or YOLO training folder" });
  if (!folder) return;
  trainFolder = folder;
  $("train-folder-name").textContent = folder;
};
$<HTMLDialogElement>("train-dialog").onclose = () => {
  const dialog = $<HTMLDialogElement>("train-dialog");
  if (dialog.returnValue === "start") void trainModel(trainFolder, $<HTMLInputElement>("train-name").value.trim());
  dialog.returnValue = "";
};

async function trainModel(folder: string, name: string) {
  if (!folder || !name) return status("Choose a training folder and give the model a name", true);
  const tools = await api.trainTools();
  if (!tools.installed && !(await ask(`Download about ${tools.download_gb} GB of training tools? This needs the internet, once.`, { title: "Train a model" }))) return;
  await job(async () => {
    status("Preparing…");
    progress.hidden = false;
    progress.removeAttribute("value");
    let score = 0;
    let checked = 0;
    const id = await api.trainModel(folder, name, (event) => {
      if (event.stage === "start") {
        checked = event.checked ?? 0;
        status(`Learning from ${event.pictures} pictures on the ${event.device === "gpu" ? "graphics card" : "processor"}…`);
      } else if (event.stage === "train") {
        progress.value = event.epoch! / event.epochs!;
        if (event.score != null) score = event.score;
        status(`Training: pass ${event.epoch} of ${event.epochs}`);
      } else if (event.message) status(`${event.message}…`);
    });
    fillModels((await api.appInfo()).models, id);
    saveLibrary();
    const result = checked
      ? `It found ${Math.round(score * 100)}% on ${checked} pictures kept back to check it.`
      : "Too few pictures to hold any back, so check it on new ones.";
    status(`Added model ${id}. ${result}`);
  });
}
$("export-media").onclick = () => exportAs("media");
$("export-json").onclick = () => exportAs("json");
$("export-csv").onclick = () => exportAs("csv");
$("open-live").onclick = () => openLive();
$("open-folder").onclick = async () => {
  const folder = await open({ directory: true });
  if (folder) await addFiles([folder]);
};
$("project-open").onclick = openProject;
$("project-save").onclick = saveProject;
$("range-start").onclick = () => setRange("start");
$("range-end").onclick = () => setRange("end");
$("range-clear").onclick = () => setRange(null);
findClass.onchange = findCount.oninput = refresh;
$("find-clips").onclick = saveClips;
$("find-copy").onclick = () => sortFiles(false);
$("find-move").onclick = () => sortFiles(true);
$<HTMLSelectElement>("dataset").onchange = (e) => {
  const select = e.target as HTMLSelectElement;
  const format = select.value;
  select.value = "";
  void saveDataset(format);
};
showLegend.onchange = () => {
  drawBoxes();
  saveLibrary();
};

threshold.oninput = () => {
  $("threshold-out").textContent = Number(threshold.value).toFixed(2);
  refresh();
};
threshold.onchange = saveLibrary;
showLabels.onchange = () => {
  drawBoxes();
  saveLibrary();
};
deviceSelect.onchange = rateSelect.onchange = slicesSelect.onchange = skipStill.onchange = saveLibrary;
modelSelect.onchange = $<HTMLInputElement>("find-text").onchange = () => {
  $("find-wrap").hidden = !isOpen(modelSelect.value);
  fillClassChoices();
  saveLibrary();
};

$("play").onclick = togglePlay;
$("step-back").onclick = () => stepFrame(-1);
$("step-fwd").onclick = () => stepFrame(1);
$<HTMLInputElement>("mute").onchange = (e) => (video.muted = (e.target as HTMLInputElement).checked);
timeline.onclick = (e) => {
  video.currentTime = (e.offsetX / timeline.clientWidth) * (current!.duration || video.duration);
};
/** Set by dragging the zoomed picture, so letting go does not also click. */
let dragged = false;
overlay.onclick = (e) => {
  if (!current || dragged) return;
  if (!drawing) return void (current.kind === "video" && togglePlay());
  // The second click of the double-click that finishes a zone is not another corner.
  if (e.detail > 1) return;
  drawing.points.push(toMedia(e));
  if (drawing.kind !== "zone" && drawing.points.length === 2) finishDrawing();
  else drawBoxes();
};
overlay.ondblclick = () => {
  if (drawing) return finishDrawing();
  Object.assign(view, { zoom: 1, x: 0, y: 0 });
  applyView();
};
$("stage").addEventListener(
  "wheel",
  (e) => {
    if (!current) return;
    e.preventDefault();
    const rect = $("stage").getBoundingClientRect();
    const zoom = Math.min(8, Math.max(1, view.zoom * (e.deltaY < 0 ? 1.2 : 1 / 1.2)));
    // The point under the pointer stays put.
    const [px, py] = [e.clientX - rect.left, e.clientY - rect.top];
    Object.assign(view, { x: px - ((px - view.x) / view.zoom) * zoom, y: py - ((py - view.y) / view.zoom) * zoom, zoom });
    applyView();
  },
  { passive: false },
);
$("stage").addEventListener("mousedown", (e) => {
  dragged = false;
  if (view.zoom === 1) return;
  const from = { x: e.clientX - view.x, y: e.clientY - view.y, startX: e.clientX, startY: e.clientY };
  const move = (m: MouseEvent) => {
    if (!dragged && Math.hypot(m.clientX - from.startX, m.clientY - from.startY) < 4) return;
    dragged = true;
    Object.assign(view, { x: m.clientX - from.x, y: m.clientY - from.y });
    applyView();
  };
  window.addEventListener("mousemove", move);
  window.addEventListener("mouseup", () => window.removeEventListener("mousemove", move), { once: true });
});
$("draw-zone").onclick = () => startDrawing("zone");
$("draw-line").onclick = () => startDrawing("line");
$("add-box").onclick = () => startDrawing("box");
$("clear-areas").onclick = () => {
  if (!current) return;
  current.areas = undefined;
  saveLibrary();
  refresh();
};
heatmap.onchange = drawBoxes;
$("pause").onclick = () => {
  const paused = $("pause").textContent === "Pause";
  $("pause").textContent = paused ? "Resume" : "Pause";
  void api.pauseJob(paused);
};
$("licences").onclick = async () => {
  try {
    $("licence-text").textContent = await api.licences();
    $<HTMLDialogElement>("licence-dialog").showModal();
  } catch (e) {
    status(String(e), true);
  }
};
video.onplay = () => ($("play").textContent = "Pause");
video.onpause = () => { $("play").textContent = "Play"; renderList(); };
video.onseeked = () => { renderList(); drawBoxes(); drawTimeline(); };
video.ontimeupdate = drawTimeline;
video.onerror = () => onMediaError(video);
image.onerror = () => onMediaError(image);

function onVideoFrame() {
  drawBoxes();
  if (!video.paused) renderList();
  video.requestVideoFrameCallback(onVideoFrame);
}
video.requestVideoFrameCallback(onVideoFrame);

// Hovering a box on the stage highlights it (the smallest box under the pointer wins).
$("stage").onmousemove = (e) => {
  if (!current) return;
  if (drawing) {
    drawing.pointer = toMedia(e);
    return drawBoxes();
  }
  const [px, py] = toMedia(e);
  let best = -1;
  let bestArea = Infinity;
  currentDetections().forEach(({ box: [x1, y1, x2, y2] }, i) => {
    const area = (x2 - x1) * (y2 - y1);
    if (px >= x1 && px <= x2 && py >= y1 && py <= y2 && area < bestArea) [best, bestArea] = [i, area];
  });
  if (best === hover) return;
  hover = best;
  [...$("detections").children].forEach((li, i) => li.classList.toggle("hover", i === hover));
  drawBoxes();
};

new ResizeObserver(() => { drawBoxes(); drawTimeline(); }).observe($("center"));

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && drawing) return startDrawing(null);
  if (e.ctrlKey && e.key.toLowerCase() === "o") {
    e.preventDefault();
    void pickFiles();
  } else if (current?.kind === "video" && !(e.target instanceof HTMLInputElement) && !(e.target instanceof HTMLSelectElement)) {
    if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    if (e.key === "ArrowLeft") stepFrame(-1);
    if (e.key === "ArrowRight") stepFrame(1);
  }
});

void getCurrentWebview().onDragDropEvent((event) => {
  const { type } = event.payload;
  document.body.classList.toggle("dragging", type === "enter" || type === "over");
  if (event.payload.type === "drop") void addFiles(event.payload.paths);
});

const ready = (async () => {
  try {
    const info = await api.appInfo();
    ffmpeg = info.ffmpeg;
    fillModels(info.models);
    if (!info.models.length) status(`No models found. Import one, or put .onnx files in ${info.models_dir}`, true);
    else if (!ffmpeg) status("ffmpeg is missing from this installation, so video is disabled. Images work.", true);
    else status("Ready");
    await restore();
  } catch (e) {
    status(String(e), true);
  }
})();
