import { Channel, invoke } from "@tauri-apps/api/core";

export type Device = "gpu" | "cpu";

export interface Detection {
  class_id: number;
  score: number;
  /** x1, y1, x2, y2 in source pixels */
  box: [number, number, number, number];
  /** the same object across video frames */
  track_id?: number;
}
export interface Frame {
  time: number;
  detections: Detection[];
}
export interface Model {
  id: string;
  name: string;
  labels: string[];
}
export interface AppInfo {
  models: Model[];
  ffmpeg: boolean;
  models_dir: string;
}
export interface MediaInfo {
  kind: "image" | "video";
  width: number;
  height: number;
  duration: number;
  fps: number;
}
export interface ImageResult {
  detections: Detection[];
  ms: number;
  device: Device;
}
export interface VideoSummary {
  frames: number;
  ms_per_frame: number;
  device: Device;
  cancelled: boolean;
}

function channel<T>(handler: (message: T) => void): Channel<T> {
  const c = new Channel<T>();
  c.onmessage = handler;
  return c;
}

export const appInfo = () => invoke<AppInfo>("app_info");
export const importModel = (path: string) => invoke<Model>("import_model", { path });
export const openMedia = (path: string) => invoke<MediaInfo>("open_media", { path });
export const makePreview = (path: string) => invoke<string>("make_preview", { path });
export const detectImage = (path: string, model: string, device: Device, slices: number) =>
  invoke<ImageResult>("detect_image", { path, model, device, slices });
export async function detectVideo(
  path: string,
  model: string,
  device: Device,
  sampleFps: number,
  range: Range,
  scan: { slices: number; skipStill: boolean },
  onFrame: (frame: Frame) => void,
): Promise<VideoSummary> {
  let received = 0;
  let expected = Infinity;
  let allArrived = () => {};
  const delivered = new Promise<void>((resolve) => (allArrived = resolve));
  const frames = channel<Frame>((frame) => {
    onFrame(frame);
    if (++received >= expected) allArrived();
  });
  const summary = await invoke<VideoSummary>("detect_video", { path, model, device, sampleFps, start: range.start, end: range.end, ...scan, onFrame: frames });
  // The command can return before its last channel messages have been delivered.
  expected = summary.frames;
  if (received < expected) await delivered;
  return summary;
}
export const cancelJob = () => invoke<void>("cancel_job");
export const exportImage = (path: string, out: string, model: string, detections: Detection[], labels: boolean, legend: boolean, blur: boolean) =>
  invoke<void>("export_image", { path, out, model, detections, labels, legend, blur });
/** Resolves to false if the export was cancelled. */
export const exportVideo = (
  path: string,
  out: string,
  model: string,
  frames: Frame[],
  labels: boolean,
  legend: boolean,
  blur: boolean,
  onProgress: (fraction: number) => void,
) => invoke<boolean>("export_video", { path, out, model, frames, labels, legend, blur, onProgress: channel(onProgress) });
export const saveText = (path: string, contents: string) => invoke<void>("save_text", { path, contents });
export const storeRead = (key: string) => invoke<string | null>("store_read", { key });
export const storeWrite = (key: string, contents: string) => invoke<void>("store_write", { key, contents });
export const storeDelete = (key: string) => invoke<void>("store_delete", { key });
export const fileStamp = (path: string) => invoke<string>("file_stamp", { path });
/** Seconds; unset means the start or end of the video. */
export interface Range {
  start?: number;
  end?: number;
}
export const expandPaths = (paths: string[]) => invoke<string[]>("expand_paths", { paths });
export const freePath = (folder: string, stem: string, extension: string) => invoke<string>("free_path", { folder, stem, extension });
export const readProject = (path: string) => invoke<string>("read_project", { path });
export const transferFile = (path: string, folder: string, remove: boolean) => invoke<string>("transfer_file", { path, folder, remove });
export const exportClips = (results: object, classes: string[], minScore: number, minCount: number, folder: string) =>
  invoke<number>("export_clips", { results, classes, minScore, minCount, folder });
export const exportDataset = (results: object[], format: string, folder: string) => invoke<number>("export_dataset", { results, format, folder });
export const pauseJob = (paused: boolean) => invoke<void>("pause_job", { paused });
export type Point = [number, number];
export interface Areas {
  zone?: Point[];
  line?: [Point, Point];
}
export interface AreaStats {
  zone: { max_at_once: number; visitors: number; average_stay: number; ranges: [number, number][] } | null;
  line: { forward: Record<string, number>; backward: Record<string, number> } | null;
}
export const areaStats = (results: object, minScore: number, classes: string[], areas: Areas) =>
  invoke<AreaStats>("area_stats", { results, minScore, classes, zone: areas.zone, line: areas.line });
export interface TrainTools {
  gpu: boolean;
  installed: boolean;
  download_gb: number;
}
export interface TrainEvent {
  stage: "setup" | "download" | "start" | "train" | "export" | "done";
  message?: string;
  device?: Device;
  epoch?: number;
  epochs?: number;
  pictures?: number;
  checked?: number;
  /** share of objects found on pictures kept back from training, 0 to 1 */
  score?: number | null;
}
export const trainTools = () => invoke<TrainTools>("train_tools");
/** Resolves to the new model's id. Stopped with `cancelJob`. */
export const trainModel = (dataset: string, name: string, onEvent: (event: TrainEvent) => void) =>
  invoke<string>("train_model", { dataset, name, epochs: null, onEvent: channel(onEvent) });
export const licences = () => invoke<string>("licences");
export interface LiveFrame {
  picture: string;
  width: number;
  height: number;
  time: number;
  detections: Detection[];
}
export const sendWebhook = (url: string, text: string, source: string, detections: object[]) =>
  invoke<void>("send_webhook", { url, text, source, detections });
export const cameras = () => invoke<string[]>("cameras");
/** Resolves when the stream is stopped with `cancelJob`, or rejects when it ends. */
export const detectLive = (source: string, model: string, device: Device, record: string | null, onFrame: (frame: LiveFrame) => void) =>
  invoke<void>("detect_live", { source, model, device, record, onFrame: channel(onFrame) });
