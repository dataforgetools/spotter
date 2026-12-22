//! A Model Context Protocol server over standard input and output: one JSON-RPC message per line.
//!
//! Requests are handled one at a time; videos are analysed and exported on their own threads.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;

use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::Engine as _;
use image::codecs::jpeg::JpegEncoder;
use image::{imageops::FilterType, RgbImage};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use spotter_lib::analyze::{self, Options, Span};
use spotter_lib::areas::{self, Point};
use spotter_lib::engine::{Device, Engine, SCORE_FLOOR};
use spotter_lib::export::{Painter, Style};
use spotter_lib::media::{self, Kind};
use spotter_lib::models::{self, Model};
use spotter_lib::results::{Filter, Results, BOX_FORMAT};

const PROTOCOLS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const DEFAULT_SCORE: f32 = 0.5;
/// Caps on what one reply may list, to keep it small in the agent's context.
const MAX_LISTED: usize = 50;
const MAX_RANGES: usize = 20;

type Engines = Mutex<HashMap<(String, Device), Engine>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Running,
    Done,
    Cancelled,
    Failed,
}

impl State {
    fn name(self) -> &'static str {
        match self {
            State::Running => "running",
            State::Done => "done",
            State::Cancelled => "cancelled",
            State::Failed => "failed",
        }
    }
}

/// A detection or export run. Detection results are kept for the life of the server.
struct Job {
    state: State,
    source: PathBuf,
    /// Set for export jobs.
    output: Option<PathBuf>,
    /// Frames so far; the header fields are filled in when the first one arrives.
    results: Option<Results>,
    progress: f64,
    error: Option<String>,
    cancel: Arc<AtomicBool>,
}

impl Job {
    fn new(source: PathBuf, output: Option<PathBuf>) -> Self {
        Job { state: State::Running, source, output, results: None, progress: 0.0, error: None, cancel: Default::default() }
    }
}

type Shared<T> = Arc<Mutex<T>>;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // A panic in a worker leaves the data usable enough to report.
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct Server {
    allowed: Vec<PathBuf>,
    engines: Arc<Engines>,
    jobs: BTreeMap<String, Shared<Job>>,
    workers: Vec<JoinHandle<()>>,
    next_id: u32,
}

/// `canonicalize` returns `\\?\C:\...`, which ffmpeg and people handle badly.
fn plain(path: PathBuf) -> PathBuf {
    match path.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(rest) if rest.get(1..2) == Some(":") => rest.into(),
        _ => path,
    }
}

impl Server {
    /// Resolves a path, following links, and checks it is inside an allowed folder.
    fn permitted(&self, path: &str, must_exist: bool) -> Result<PathBuf> {
        let path = self.allowed[0].join(path);
        let resolved = if must_exist || path.exists() {
            path.canonicalize().with_context(|| format!("cannot open {}", path.display()))?
        } else {
            let (Some(parent), Some(name)) = (path.parent(), path.file_name()) else {
                bail!("{} is not a file path", path.display());
            };
            parent.canonicalize().with_context(|| format!("no such folder: {}", parent.display()))?.join(name)
        };
        let resolved = plain(resolved);
        ensure!(
            self.allowed.iter().any(|folder| resolved.starts_with(folder)),
            "{} is outside the folders this server may use: {}",
            resolved.display(),
            self.allowed.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
        );
        Ok(resolved)
    }

    fn add(&mut self, job: Job) -> (String, Shared<Job>) {
        self.next_id += 1;
        let id = format!("{}-{}", if job.output.is_some() { "export" } else { "job" }, self.next_id);
        let job = Arc::new(Mutex::new(job));
        self.jobs.insert(id.clone(), job.clone());
        (id, job)
    }

    fn job(&self, id: &str) -> Result<&Shared<Job>> {
        self.jobs.get(id).ok_or_else(|| anyhow!("no job \"{id}\"; ids last only while this server runs"))
    }

    /// The results of a detection job, which may still be running.
    fn results(&self, id: &str) -> Result<Results> {
        let job = lock(self.job(id)?);
        job.results.clone().ok_or_else(|| match &job.error {
            Some(error) => anyhow!("{id} failed: {error}"),
            None => anyhow!("{id} has no detections yet"),
        })
    }
}

fn find_model(id: Option<&str>) -> Result<Model> {
    let available = models::list(&models::default_dirs());
    let chosen = match id {
        Some(id) => models::resolve(&available, id),
        None => models::preferred(&available).cloned(),
    };
    chosen.ok_or_else(|| anyhow!("model \"{}\" not found; call list_models", id.unwrap_or("any")))
}

fn filter(min_score: Option<f32>, classes: &[String]) -> Filter {
    Filter {
        min_score: min_score.unwrap_or(DEFAULT_SCORE),
        classes: classes.iter().map(|c| c.trim().to_lowercase()).filter(|c| !c.is_empty()).collect(),
    }
}

fn check_classes(filter: &Filter, model: &Model) -> Result<()> {
    for class in &filter.classes {
        ensure!(
            model.labels.iter().any(|l| l.eq_ignore_ascii_case(class)),
            "{} has no class \"{class}\"; call list_models",
            model.id
        );
    }
    Ok(())
}

/// Analyses one file into `job`, keeping every detection so later queries can filter.
fn analyse(engines: &Engines, job: &Mutex<Job>, model: &Model, device: Device, sample_fps: f64, span: Span, slices: u32) {
    let (source, cancel) = {
        let job = lock(job);
        (job.source.clone(), job.cancel.clone())
    };
    let filter = Filter { min_score: SCORE_FLOOR, classes: Vec::new() };
    let options = Options { model, sample_fps, span, filter, slices: slices.min(4), skip_still: false };
    let outcome = analyze::run(
        &source,
        &options,
        &cancel,
        |frame, width, height| {
            // Locked per frame, so other requests can use the models during a long video.
            let mut engines = lock(engines);
            let key = (model.id.clone(), device);
            if !engines.contains_key(&key) {
                // Each list of phrases is its own engine, and they are large: keep only the latest.
                if model.is_open() {
                    engines.retain(|(id, _), _| !id.starts_with("find"));
                }
                engines.insert(key.clone(), Engine::load(model, device)?);
            }
            let engine = engines.get_mut(&key).expect("just loaded");
            Ok((engine.detect_frame(frame, width, height, options.slices)?, engine.device))
        },
        |step| {
            let mut job = lock(job);
            job.progress = (step.index + 1) as f64 / step.total.max(step.index + 1) as f64;
            let results = job.results.get_or_insert_with(|| Results {
                source: source.display().to_string(),
                width: step.info.width,
                height: step.info.height,
                model: model.id.clone(),
                device: step.device,
                sample_fps,
                partial: true,
                start: (span.start > 0.0).then_some(span.start),
                end: span.end,
                threshold: 0.1,
                box_format: BOX_FORMAT.into(),
                frames: Vec::new(),
            });
            results.frames.push(step.frame.clone());
            Ok(())
        },
    );
    let mut job = lock(job);
    match outcome {
        Ok(results) => {
            job.state = if results.partial { State::Cancelled } else { State::Done };
            if !results.partial {
                job.progress = 1.0;
            }
            // Cancelled before the first frame: nothing ran, so there is nothing to report.
            job.results = (!results.frames.is_empty()).then_some(results);
        }
        Err(failure) => {
            job.state = State::Failed;
            job.error = Some(failure.to_string());
        }
    }
}

/// Counts and time ranges: enough to answer most questions without listing boxes.
fn summary(results: &Results, filter: &Filter) -> Value {
    let mut classes = json!(results.summary(filter));
    for class in classes.as_array_mut().into_iter().flatten() {
        let ranges = class["ranges"].as_array_mut().expect("ranges are a list");
        if ranges.len() > MAX_RANGES {
            let more = ranges.len() - MAX_RANGES;
            ranges.truncate(MAX_RANGES);
            class["more_ranges"] = json!(more);
        }
    }
    json!({
        "source": results.source, "width": results.width, "height": results.height,
        "model": results.model, "device": results.device, "frames_analysed": results.frames.len(),
        "min_score": filter.min_score, "classes": classes,
    })
}

fn status(id: &str, job: &Job, filter: &Filter) -> Value {
    let mut value = match (&job.results, &job.output) {
        (Some(results), None) => summary(results, filter),
        _ => json!({ "source": job.source }),
    };
    value["job_id"] = json!(id);
    value["state"] = json!(job.state.name());
    value["progress"] = json!((job.progress * 1000.0).round() / 1000.0);
    if let Some(output) = &job.output {
        value["output"] = json!(output);
    }
    if let Some(error) = &job.error {
        value["error"] = json!(error);
    }
    value
}

fn text(value: Value) -> Value {
    json!({ "type": "text", "text": value.to_string() })
}

/// Draws the boxes and returns a JPEG no larger than `max_size` on its longest side.
fn picture(mut image: RgbImage, results: &Results, index: usize, filter: &Filter, labels: bool, max_size: u32) -> Result<Value> {
    let mut shown = results.filtered(filter);
    let detections = if index < shown.frames.len() { shown.export_frames().swap_remove(index).detections } else { Vec::new() };
    // Names come from the unfiltered results so every class id resolves.
    shown.frames = results.frames.clone();
    Painter::new(shown.class_names(), Style { labels, legend: false, blur: false })?.draw(&mut image, &detections);
    let longest = image.width().max(image.height());
    let max_size = max_size.clamp(64, 4096);
    if longest > max_size {
        let scale = |v: u32| (v as u64 * max_size as u64 / longest as u64).max(1) as u32;
        image = image::imageops::resize(&image, scale(image.width()), scale(image.height()), FilterType::Triangle);
    }
    let mut bytes = Cursor::new(Vec::new());
    image.write_with_encoder(JpegEncoder::new_with_quality(&mut bytes, 85))?;
    let data = base64::engine::general_purpose::STANDARD.encode(bytes.into_inner());
    Ok(json!({ "type": "image", "data": data, "mimeType": "image/jpeg" }))
}

fn arguments<T: DeserializeOwned>(value: Value) -> Result<T> {
    serde_json::from_value(value).context("wrong arguments")
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PathArgs {
    path: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DetectArgs {
    path: String,
    model: Option<String>,
    device: Option<Device>,
    min_score: Option<f32>,
    #[serde(default)]
    classes: Vec<String>,
    #[serde(default)]
    annotate: bool,
    slices: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VideoArgs {
    path: String,
    model: Option<String>,
    device: Option<Device>,
    fps: Option<f64>,
    start: Option<f64>,
    end: Option<f64>,
    slices: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JobArgs {
    job_id: String,
    min_score: Option<f32>,
    #[serde(default)]
    classes: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryArgs {
    job_id: String,
    min_score: Option<f32>,
    #[serde(default)]
    classes: Vec<String>,
    min_count: Option<usize>,
    start: Option<f64>,
    end: Option<f64>,
    offset: Option<usize>,
    limit: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FrameArgs {
    job_id: String,
    #[serde(default)]
    time: f64,
    min_score: Option<f32>,
    #[serde(default)]
    classes: Vec<String>,
    labels: Option<bool>,
    max_size: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AreaArgs {
    job_id: String,
    zone: Option<Vec<Point>>,
    line: Option<[Point; 2]>,
    min_score: Option<f32>,
    #[serde(default)]
    classes: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExportArgs {
    job_id: String,
    path: String,
    min_score: Option<f32>,
    #[serde(default)]
    classes: Vec<String>,
    labels: Option<bool>,
    #[serde(default)]
    legend: bool,
    #[serde(default)]
    blur: bool,
    #[serde(default)]
    overwrite: bool,
}

impl Server {
    /// Runs a tool and returns its content blocks.
    fn call(&mut self, name: &str, args: Value) -> Result<Vec<Value>> {
        match name {
            "list_models" => {
                let available = models::list(&models::default_dirs());
                let common = available.first().map(|m| m.labels.clone()).unwrap_or_default();
                let list: Vec<Value> = available
                    .iter()
                    .map(|m| {
                        let mut model = json!({ "id": m.id, "name": m.name });
                        // Listed per model only where it differs, to avoid repeating 80 names.
                        if m.labels != common {
                            model["classes"] = json!(m.labels);
                        }
                        model
                    })
                    .collect();
                Ok(vec![text(json!({ "models": list, "classes": common, "allowed_folders": self.allowed }))])
            }
            "media_info" => {
                let args: PathArgs = arguments(args)?;
                let path = self.permitted(&args.path, true)?;
                let mut value = serde_json::to_value(media::probe(&path)?)?;
                value["bytes"] = json!(std::fs::metadata(&path)?.len());
                value["source"] = json!(path);
                Ok(vec![text(value)])
            }
            "detect_image" => {
                let args: DetectArgs = arguments(args)?;
                let path = self.permitted(&args.path, true)?;
                ensure!(media::is_image(&path), "not an image; use start_video_job for videos");
                let model = find_model(args.model.as_deref())?;
                let filter = filter(args.min_score, &args.classes);
                check_classes(&filter, &model)?;
                let (id, job) = self.add(Job::new(path.clone(), None));
                analyse(&self.engines, &job, &model, args.device.unwrap_or(Device::Gpu), 0.0, Span::default(), args.slices.unwrap_or(0));
                let results = self.results(&id)?;
                let found = filter.apply(&results.frames[0].detections);
                let mut value = summary(&results, &filter);
                let object = value.as_object_mut().expect("summary is an object");
                object.remove("frames_analysed");
                // Time ranges mean nothing for a single picture.
                let counts: serde_json::Map<String, Value> =
                    results.summary(&filter).into_iter().map(|c| (c.label, json!(c.max_in_frame))).collect();
                object.insert("classes".into(), Value::Object(counts));
                value["job_id"] = json!(id);
                value["total"] = json!(found.len());
                value["detections"] = json!(found.iter().take(MAX_LISTED).collect::<Vec<_>>());
                let mut content = vec![text(value)];
                if args.annotate {
                    content.push(picture(media::load_image(&path)?, &results, 0, &filter, true, 1280)?);
                }
                Ok(content)
            }
            "start_video_job" => {
                let args: VideoArgs = arguments(args)?;
                let path = self.permitted(&args.path, true)?;
                let info = media::probe(&path)?;
                ensure!(matches!(info.kind, Kind::Video), "not a video; use detect_image");
                let sample_fps = args.fps.unwrap_or(5.0);
                ensure!(sample_fps >= 0.0 && sample_fps.is_finite(), "fps must be 0 or more");
                let model = find_model(args.model.as_deref())?;
                let device = args.device.unwrap_or(Device::Gpu);
                let span = Span { start: args.start.unwrap_or(0.0), end: args.end };
                span.check(info.duration)?;
                let (id, job) = self.add(Job::new(path, None));
                let engines = self.engines.clone();
                self.workers.push(std::thread::spawn(move || analyse(&engines, &job, &model, device, sample_fps, span, args.slices.unwrap_or(0))));
                let length = span.end.unwrap_or(info.duration).min(info.duration) - span.start;
                let frames = (length * analyze::effective_fps(sample_fps, &info)).round();
                Ok(vec![text(json!({ "job_id": id, "state": "running", "duration": info.duration, "frames_to_analyse": frames }))])
            }
            "job_status" => {
                let args: JobArgs = arguments(args)?;
                let job = lock(self.job(&args.job_id)?);
                Ok(vec![text(status(&args.job_id, &job, &filter(args.min_score, &args.classes)))])
            }
            "cancel_job" => {
                let args: JobArgs = arguments(args)?;
                let job = lock(self.job(&args.job_id)?);
                job.cancel.store(true, Ordering::Relaxed);
                let state = if job.state == State::Running { "cancelling" } else { job.state.name() };
                Ok(vec![text(json!({ "job_id": args.job_id, "state": state }))])
            }
            "query_detections" => {
                let args: QueryArgs = arguments(args)?;
                let results = self.results(&args.job_id)?;
                let filter = filter(args.min_score, &args.classes);
                let min_count = args.min_count.unwrap_or(1);
                let (start, end) = (args.start.unwrap_or(0.0), args.end.unwrap_or(f64::INFINITY));
                let matches: Vec<(f64, Vec<_>)> = results
                    .frames
                    .iter()
                    .filter(|f| f.time >= start && f.time <= end)
                    .map(|f| (f.time, filter.apply(&f.detections)))
                    .filter(|(_, found)| found.len() >= min_count)
                    .collect();
                let offset = args.offset.unwrap_or(0).min(matches.len());
                let limit = args.limit.unwrap_or(20).clamp(1, MAX_LISTED);
                let mut listed = 0;
                let mut page = Vec::new();
                for (time, found) in matches.iter().skip(offset).take(limit) {
                    let room = (MAX_LISTED * 2usize).saturating_sub(listed);
                    if room == 0 {
                        break;
                    }
                    listed += found.len().min(room);
                    page.push(json!({ "time": time, "count": found.len(), "detections": found.iter().take(room).collect::<Vec<_>>() }));
                }
                let next = offset + page.len();
                let state = lock(self.job(&args.job_id)?).state;
                Ok(vec![text(json!({
                    "job_id": args.job_id, "state": state.name(), "matching_frames": matches.len(),
                    "first_match": matches.first().map(|m| m.0), "last_match": matches.last().map(|m| m.0),
                    "frames": page, "next_offset": (next < matches.len()).then_some(next),
                }))])
            }
            "get_frame" => {
                let args: FrameArgs = arguments(args)?;
                let results = self.results(&args.job_id)?;
                let source = lock(self.job(&args.job_id)?).source.clone();
                // Show the analysed frame at or before the time asked for, so boxes match the picture.
                let index = results.frames.iter().rposition(|f| f.time <= args.time + 1e-3).unwrap_or(0);
                let time = results.frames.get(index).map_or(0.0, |f| f.time);
                let image = if media::is_image(&source) {
                    media::load_image(&source)?
                } else {
                    media::frame_at(&source, time, results.width, results.height)?
                };
                let filter = filter(args.min_score, &args.classes);
                let found = results.frames.get(index).map_or(0, |f| filter.apply(&f.detections).len());
                let image = picture(image, &results, index, &filter, args.labels.unwrap_or(true), args.max_size.unwrap_or(1280))?;
                Ok(vec![text(json!({ "time": time, "objects_drawn": found })), image])
            }
            "area_counts" => {
                let args: AreaArgs = arguments(args)?;
                let results = self.results(&args.job_id)?;
                let filter = filter(args.min_score, &args.classes);
                ensure!(args.zone.is_some() || args.line.is_some(), "give a zone, a line or both");
                let mut value = json!({ "job_id": args.job_id });
                if let Some(zone) = &args.zone {
                    ensure!(zone.len() >= 3, "a zone needs at least three points");
                    value["zone"] = json!(areas::zone(&results, zone, &filter));
                }
                if let Some([a, b]) = args.line {
                    value["line"] = json!(areas::line(&results, a, b, &filter));
                }
                Ok(vec![text(value)])
            }
            "export_results" => {
                let args: ExportArgs = arguments(args)?;
                let (source, state) = {
                    let job = lock(self.job(&args.job_id)?);
                    (job.source.clone(), job.state)
                };
                ensure!(state != State::Running, "{} is still running", args.job_id);
                let filter = filter(args.min_score, &args.classes);
                let results = self.results(&args.job_id)?.filtered(&filter);
                let out = self.permitted(&args.path, false)?;
                ensure!(args.overwrite || !out.exists(), "{} already exists; pass overwrite to replace it", out.display());
                let style = Style { labels: args.labels.unwrap_or(true), legend: args.legend, blur: args.blur };
                let extension = out.extension().and_then(|e| e.to_str()).unwrap_or_default();
                if !extension.eq_ignore_ascii_case("mp4") {
                    results.export(&source, &out, style, args.overwrite, &AtomicBool::new(false), |_| {})?;
                    return Ok(vec![text(json!({ "written": out }))]);
                }
                ensure!(!media::is_image(&source), "an image cannot be exported as a video");
                ensure!(!media::same_file(&source, &out), "choose a different file name from the original");
                // Re-encoding takes as long as a video job, so it runs as one.
                let (id, job) = self.add(Job::new(source.clone(), Some(out.clone())));
                let overwrite = args.overwrite;
                let worker_job = job.clone();
                self.workers.push(std::thread::spawn(move || {
                    let cancel = lock(&worker_job).cancel.clone();
                    let outcome = results.export(&source, &out, style, overwrite, &cancel, |fraction| {
                        lock(&worker_job).progress = fraction;
                    });
                    let mut job = lock(&worker_job);
                    match outcome {
                        Ok(true) => (job.state, job.progress) = (State::Done, 1.0),
                        Ok(false) => job.state = State::Cancelled,
                        Err(e) => (job.state, job.error) = (State::Failed, Some(format!("{e:#}"))),
                    }
                }));
                let value = status(&id, &lock(&job), &filter);
                Ok(vec![text(value)])
            }
            other => bail!("unknown tool {other}"),
        }
    }

    /// The reply to one message, or `None` for notifications.
    fn handle(&mut self, message: &Value) -> Option<Value> {
        let id = message.get("id")?.clone();
        // A reply to a request of ours; we send none.
        let method = message.get("method")?.as_str().unwrap_or_default();
        let params = &message["params"];
        let result = match method {
            "initialize" => {
                let asked = params["protocolVersion"].as_str().unwrap_or_default();
                json!({
                    "protocolVersion": PROTOCOLS.iter().find(|&&v| v == asked).unwrap_or(&PROTOCOLS[0]),
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "spotter", "version": env!("CARGO_PKG_VERSION") },
                    "instructions": "Local object detection. Use detect_image for pictures. For videos call start_video_job, \
                        poll job_status until it is done, then query_detections for details and get_frame to look. \
                        In video, unique is an estimate of distinct objects from tracking; max_in_frame is the most seen at once.",
                })
            }
            "ping" => json!({}),
            "tools/list" => json!({ "tools": tools() }),
            "tools/call" => {
                let name = params["name"].as_str().unwrap_or_default();
                let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                match self.call(name, args) {
                    Ok(content) => json!({ "content": content }),
                    Err(e) => json!({ "content": [{ "type": "text", "text": format!("{e:#}") }], "isError": true }),
                }
            }
            _ => {
                let error = json!({ "code": -32601, "message": format!("unknown method {method}") });
                return Some(json!({ "jsonrpc": "2.0", "id": id, "error": error }));
            }
        };
        Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
    }
}

fn tools() -> Value {
    let path = json!({ "type": "string", "description": "File path; relative paths start at the first allowed folder" });
    let job = json!({ "type": "string", "description": "Id from detect_image or start_video_job" });
    let model = json!({ "type": "string", "description": "x (default, most accurate), l, m, s (fastest), an imported model, or find:<comma-separated things> to look for anything you name (find-accurate: is slower and better)" });
    let device = json!({ "type": "string", "enum": ["gpu", "cpu"], "description": "Default gpu, with CPU fallback" });
    let score = json!({ "type": "number", "minimum": 0.1, "maximum": 1, "description": "Default 0.5" });
    let slices = json!({ "type": "integer", "minimum": 0, "maximum": 4, "description": "2 to 4 also examines tiles, to find small or distant objects; slower" });
    let classes = json!({ "type": "array", "items": { "type": "string" }, "description": "Only these class names" });
    let tool = |name: &str, description: &str, read_only: bool, properties: Value, required: &[&str]| {
        json!({
            "name": name, "description": description,
            "inputSchema": { "type": "object", "properties": properties, "required": required, "additionalProperties": false },
            "annotations": { "readOnlyHint": read_only, "openWorldHint": false },
        })
    };
    json!([
        tool("list_models", "Models available, the classes they detect, and the folders that may be used.", true, json!({}), &[]),
        tool("media_info", "Size, duration and frame rate of an image or video.", true, json!({ "path": path }), &["path"]),
        tool("detect_image", "Find objects in one image. Boxes are x1,y1,x2,y2 pixels. Returns a job_id for later queries or export.", true,
            json!({ "path": path, "model": model, "device": device, "min_score": score, "classes": classes,
                "slices": slices, "annotate": { "type": "boolean", "description": "Also return the picture with boxes drawn" } }), &["path"]),
        tool("start_video_job", "Start analysing a video and return a job_id straight away. It can take minutes.", true,
            json!({ "path": path, "model": model, "device": device,
                "fps": { "type": "number", "minimum": 0, "description": "Frames analysed per second of video; default 5, 0 = every frame" },
                "start": { "type": "number", "description": "Analyse from this second" },
                "end": { "type": "number", "description": "Analyse up to this second" }, "slices": slices }), &["path"]),
        tool("job_status", "Progress of a job, with per-class counts and time ranges so far.", true,
            json!({ "job_id": job, "min_score": score, "classes": classes }), &["job_id"]),
        tool("cancel_job", "Stop a running job. Frames already analysed are kept.", false, json!({ "job_id": job }), &["job_id"]),
        tool("query_detections", "Frames matching a class, score, count or time range, a page at a time. \
            For 'more than 5 people' use classes [\"person\"] and min_count 6.", true,
            json!({ "job_id": job, "classes": classes, "min_score": score,
                "min_count": { "type": "integer", "minimum": 0, "description": "Least matching objects in a frame; default 1" },
                "start": { "type": "number", "description": "Seconds" }, "end": { "type": "number", "description": "Seconds" },
                "offset": { "type": "integer", "minimum": 0 },
                "limit": { "type": "integer", "minimum": 1, "maximum": 50, "description": "Frames per page; default 20" } }), &["job_id"]),
        tool("get_frame", "One analysed frame as a picture with boxes drawn, to check by eye.", true,
            json!({ "job_id": job, "time": { "type": "number", "description": "Seconds" }, "classes": classes, "min_score": score,
                "labels": { "type": "boolean" },
                "max_size": { "type": "integer", "description": "Longest side in pixels; default 1280" } }), &["job_id"]),
        tool("area_counts", "How many objects are in a zone (with visitors and average stay) or cross a line. \
            Points are [x, y] in source pixels; objects are placed at the bottom middle of their boxes.", true,
            json!({ "job_id": job, "classes": classes, "min_score": score,
                "zone": { "type": "array", "items": { "type": "array", "items": { "type": "number" } }, "description": "Corners, at least three" },
                "line": { "type": "array", "items": { "type": "array", "items": { "type": "number" } }, "description": "Two ends" } }), &["job_id"]),
        tool("export_results", "Write results to a file chosen by its extension: .json, .csv, .png/.jpg (annotated image) or \
            .mp4 (annotated video; returns a new job_id to poll). Does not replace files unless overwrite is true.", false,
            json!({ "job_id": job, "path": path, "classes": classes, "min_score": score, "labels": { "type": "boolean" },
                "legend": { "type": "boolean", "description": "Add a corner panel of object counts; off by default" },
                "blur": { "type": "boolean", "description": "Pixelate the objects instead of boxing them" },
                "overwrite": { "type": "boolean" } }), &["job_id", "path"]),
    ])
}

/// Serves until standard input closes.
pub fn serve(allow: &[PathBuf]) -> Result<()> {
    let allowed = allow
        .iter()
        .map(|folder| {
            let resolved = folder.canonicalize().with_context(|| format!("cannot open folder {}", folder.display()))?;
            ensure!(Path::is_dir(&resolved), "{} is not a folder", folder.display());
            Ok(plain(resolved))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut server =
        Server { allowed, engines: Default::default(), jobs: BTreeMap::new(), workers: Vec::new(), next_id: 0 };

    let mut out = std::io::stdout();
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(message) => server.handle(&message),
            Err(e) => Some(json!({ "jsonrpc": "2.0", "id": null, "error": { "code": -32700, "message": e.to_string() } })),
        };
        if let Some(reply) = reply {
            writeln!(out, "{reply}")?;
            out.flush()?;
        }
    }
    // Stop the workers and let them remove half-written files.
    for job in server.jobs.values() {
        lock(job).cancel.store(true, Ordering::Relaxed);
    }
    for worker in server.workers {
        let _ = worker.join();
    }
    Ok(())
}
