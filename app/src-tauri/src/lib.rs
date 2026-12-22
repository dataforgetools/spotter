pub mod alert;
pub mod analyze;
pub mod areas;
pub mod collect;
pub mod engine;
pub mod export;
pub mod live;
pub mod media;
pub mod models;
pub mod results;
pub mod store;
pub mod tracker;
pub mod train;

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Result};
use base64::Engine as _;
use serde::Serialize;
use tauri::ipc::Channel;
use tauri::{AppHandle, Manager, State};

use engine::{Detection, Device, Engine};
use export::{Frame, Painter, Style};
use media::MediaInfo;
use models::Model;
use results::{Filter, Results};

const MAX_SLICES: u32 = 4;

struct Loaded {
    model: PathBuf,
    /// Differs between loads of one file when the typed phrases do.
    labels: Vec<String>,
    requested: Device,
    engine: Engine,
}

#[derive(Default, Clone)]
struct AppState {
    loaded: Arc<Mutex<Option<Loaded>>>,
    cancel: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
}

impl AppState {
    /// Runs `work` with the requested model, loading it only when the choice changes.
    fn with_engine<T>(&self, model: &Model, device: Device, work: impl FnOnce(&mut Engine) -> Result<T>) -> Result<T> {
        let mut slot = self.loaded.lock().map_err(|_| anyhow!("inference engine crashed; restart the app"))?;
        if !slot.as_ref().is_some_and(|l| l.model == model.path && l.labels == model.labels && l.requested == device) {
            *slot = None;
            let engine = Engine::load(model, device)?;
            *slot = Some(Loaded { model: model.path.clone(), labels: model.labels.clone(), requested: device, engine });
        }
        work(&mut slot.as_mut().expect("just loaded").engine)
    }
}

/// Keeps slow work off the UI thread and turns errors into messages for the frontend.
async fn blocking<T: Send + 'static>(work: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(work)
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

fn imported_models_dir(app: &AppHandle) -> Result<PathBuf> {
    Ok(app.path().app_data_dir()?.join("models"))
}

fn all_models(app: &AppHandle) -> Vec<Model> {
    let mut dirs = Vec::new();
    dirs.extend(imported_models_dir(app).ok());
    dirs.extend(app.path().resource_dir().ok().map(|d| d.join("models")));
    if cfg!(debug_assertions) {
        dirs.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    }
    models::list(&dirs)
}

fn find_model(app: &AppHandle, id: &str) -> Result<Model> {
    models::resolve(&all_models(app), id).ok_or_else(|| anyhow!("model {id} not found"))
}

#[derive(Serialize)]
struct AppInfo {
    models: Vec<Model>,
    ffmpeg: bool,
    models_dir: PathBuf,
}

#[tauri::command]
async fn app_info(app: AppHandle) -> Result<AppInfo, String> {
    blocking(move || {
        Ok(AppInfo {
            models: all_models(&app),
            ffmpeg: media::has_ffmpeg(),
            models_dir: imported_models_dir(&app)?,
        })
    })
    .await
}

#[tauri::command]
async fn import_model(app: AppHandle, path: PathBuf) -> Result<Model, String> {
    blocking(move || {
        let id = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_owned();
        Engine::load(&Model { id, name: String::new(), labels: Vec::new(), path: path.clone() }, Device::Cpu)?;
        let dir = imported_models_dir(&app)?;
        std::fs::create_dir_all(&dir)?;
        let name = path.file_name().ok_or_else(|| anyhow!("not a file"))?;
        let target = dir.join(name);
        ensure!(path != target, "that model is already imported");
        std::fs::copy(&path, &target)?;
        let names = path.with_extension("txt");
        if names.exists() {
            std::fs::copy(names, target.with_extension("txt"))?;
        }
        let id = target.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_owned();
        find_model(&app, &id)
    })
    .await
}

#[tauri::command]
async fn open_media(app: AppHandle, path: PathBuf) -> Result<MediaInfo, String> {
    blocking(move || {
        let info = media::probe(&path)?;
        app.asset_protocol_scope().allow_file(&path)?;
        Ok(info)
    })
    .await
}

/// Makes a copy the webview can display, for formats it cannot decode itself.
#[tauri::command]
async fn make_preview(app: AppHandle, path: PathBuf) -> Result<PathBuf, String> {
    blocking(move || {
        let meta = std::fs::metadata(&path)?;
        let mut hasher = DefaultHasher::new();
        (&path, meta.len(), meta.modified()?).hash(&mut hasher);
        let dir = app.path().app_cache_dir()?.join("previews");
        std::fs::create_dir_all(&dir)?;
        let image = media::is_image(&path);
        let out = dir.join(format!("{:016x}.{}", hasher.finish(), if image { "png" } else { "mp4" }));
        if !out.exists() {
            if image {
                media::load_image(&path)?.save(&out)?;
            } else {
                transcode_preview(&path, &out)?;
            }
        }
        app.asset_protocol_scope().allow_file(&out)?;
        Ok(out)
    })
    .await
}

fn transcode_preview(path: &Path, out: &Path) -> Result<()> {
    let info = media::probe(path)?;
    let scale = (1280.0 / info.width.max(info.height) as f64).min(1.0);
    let even = |v: u32| ((v as f64 * scale) as u32 & !1).max(2);
    let partial = out.with_extension("part.mp4");
    let result = media::command("ffmpeg")
        .args(["-v", "error", "-nostdin", "-y", "-format_whitelist", media::FORMATS, "-i"])
        .arg(path)
        .args(["-map", "0:v:0", "-map", "0:a:0?", "-vf"])
        .arg(format!("scale={}:{},setsar=1", even(info.width), even(info.height)))
        .args(["-c:v", "h264_mf", "-rate_control", "quality", "-quality", "65", "-pix_fmt", "yuv420p", "-c:a", "aac"])
        .arg(&partial)
        .stderr(Stdio::piped())
        .output()?;
    if !result.status.success() {
        let _ = std::fs::remove_file(&partial);
        bail!("ffmpeg failed: {}", String::from_utf8_lossy(&result.stderr).trim());
    }
    std::fs::rename(partial, out)?;
    Ok(())
}

#[derive(Serialize)]
struct ImageResult {
    detections: Vec<Detection>,
    ms: f64,
    device: Device,
}

#[tauri::command]
async fn detect_image(
    app: AppHandle,
    state: State<'_, AppState>,
    path: PathBuf,
    model: String,
    device: Device,
    slices: u32,
) -> Result<ImageResult, String> {
    let state = state.inner().clone();
    blocking(move || {
        let model = find_model(&app, &model)?;
        let picture = media::load_image(&path)?;
        let input = if slices < 2 { media::model_input(&picture, model.input_side()) } else { picture.clone() };
        state.with_engine(&model, device, |engine| {
            let started = Instant::now();
            let detections = engine.detect_frame(&input, picture.width(), picture.height(), slices.min(MAX_SLICES))?;
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok(ImageResult { detections, ms, device: engine.device })
        })
    })
    .await
}

#[derive(Serialize, Clone)]
struct FrameEvent {
    time: f64,
    detections: Vec<Detection>,
}

#[derive(Serialize)]
struct VideoSummary {
    frames: u64,
    ms_per_frame: f64,
    device: Device,
    cancelled: bool,
}

#[tauri::command]
async fn detect_video(
    app: AppHandle,
    state: State<'_, AppState>,
    path: PathBuf,
    model: String,
    device: Device,
    sample_fps: f64,
    start: Option<f64>,
    end: Option<f64>,
    slices: u32,
    skip_still: bool,
    on_frame: Channel<FrameEvent>,
) -> Result<VideoSummary, String> {
    let state = state.inner().clone();
    state.cancel.store(false, Ordering::Relaxed);
    state.pause.store(false, Ordering::Relaxed);
    blocking(move || {
        let model = find_model(&app, &model)?;
        let info = media::probe(&path)?;
        let fps = analyze::effective_fps(sample_fps, &info);
        let span = analyze::Span { start: start.unwrap_or(0.0), end };
        span.check(info.duration)?;
        state.with_engine(&model, device, |engine| {
            let started = Instant::now();
            let device = engine.device;
            let slices = slices.min(MAX_SLICES);
            let scan = analyze::Scan { fps, span, size: analyze::decode_size(slices, &info, model.input_side()), skip_still, source: (info.width, info.height) };
            let (count, cancelled) = analyze::video(
                &path,
                scan,
                &state.cancel,
                |frame| {
                    while state.pause.load(Ordering::Relaxed) && !state.cancel.load(Ordering::Relaxed) {
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                    engine.detect_frame(frame, info.width, info.height, slices)
                },
                |time, detections| Ok(on_frame.send(FrameEvent { time, detections })?),
            )?;
            let ms_per_frame = started.elapsed().as_secs_f64() * 1000.0 / count.max(1) as f64;
            Ok(VideoSummary { frames: count, ms_per_frame, device, cancelled })
        })
    })
    .await
}

#[tauri::command]
fn pause_job(state: State<'_, AppState>, paused: bool) {
    state.pause.store(paused, Ordering::Relaxed);
}

#[tauri::command]
fn cancel_job(state: State<'_, AppState>) {
    state.cancel.store(true, Ordering::Relaxed);
}

/// Class names for drawing, from whichever model produced the detections.
fn painter(app: &AppHandle, model: &str, style: Style) -> Result<Painter> {
    Painter::new(find_model(app, model)?.labels, style)
}

#[tauri::command]
async fn export_image(
    app: AppHandle,
    path: PathBuf,
    out: PathBuf,
    model: String,
    detections: Vec<Detection>,
    labels: bool,
    legend: bool,
    blur: bool,
) -> Result<(), String> {
    let style = Style { labels, legend, blur };
    blocking(move || export::image(&path, &out, &detections, &painter(&app, &model, style)?)).await
}

#[tauri::command]
async fn export_video(
    app: AppHandle,
    state: State<'_, AppState>,
    path: PathBuf,
    out: PathBuf,
    model: String,
    frames: Vec<Frame>,
    labels: bool,
    legend: bool,
    blur: bool,
    on_progress: Channel<f64>,
) -> Result<bool, String> {
    let state = state.inner().clone();
    state.cancel.store(false, Ordering::Relaxed);
    blocking(move || {
        let painter = painter(&app, &model, Style { labels, legend, blur })?;
        export::video(&path, &out, &frames, &painter, &state.cancel, |fraction| {
            let _ = on_progress.send(fraction);
        })
    })
    .await
}

#[tauri::command]
fn save_text(path: PathBuf, contents: String) -> Result<(), String> {
    std::fs::write(path, contents).map_err(|e| e.to_string())
}

fn store(app: &AppHandle) -> Result<store::Store> {
    Ok(store::Store::new(app.path().app_data_dir()?.join("library")))
}

#[tauri::command]
async fn store_read(app: AppHandle, key: String) -> Result<Option<String>, String> {
    blocking(move || store(&app)?.read(&key)).await
}

#[tauri::command]
async fn store_write(app: AppHandle, key: String, contents: String) -> Result<(), String> {
    blocking(move || store(&app)?.write(&key, &contents)).await
}

#[tauri::command]
async fn store_delete(app: AppHandle, key: String) -> Result<(), String> {
    blocking(move || store(&app)?.delete(&key)).await
}

/// Changes when the file does, so saved results are not shown over different content.
#[tauri::command]
async fn file_stamp(path: PathBuf) -> Result<String, String> {
    blocking(move || {
        let meta = std::fs::metadata(&path)?;
        let modified = meta.modified()?.duration_since(std::time::UNIX_EPOCH)?;
        Ok(format!("{}-{}", meta.len(), modified.as_millis()))
    })
    .await
}

/// Replaces folders with the images and videos directly inside them.
#[tauri::command]
async fn expand_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>, String> {
    blocking(move || {
        let mut files = Vec::new();
        for path in paths {
            if path.is_dir() {
                files.extend(media::list_folder(&path)?);
            } else {
                files.push(path);
            }
        }
        Ok(files)
    })
    .await
}

/// A path in `folder` that does not exist yet.
#[tauri::command]
fn free_path(folder: PathBuf, stem: String, extension: String) -> PathBuf {
    collect::free_path(&folder, &stem, &extension)
}

#[tauri::command]
async fn transfer_file(path: PathBuf, folder: PathBuf, remove: bool) -> Result<PathBuf, String> {
    blocking(move || collect::transfer(&path, &folder, remove)).await
}

#[tauri::command]
async fn export_clips(results: Results, classes: Vec<String>, min_score: f32, min_count: usize, folder: PathBuf) -> Result<usize, String> {
    blocking(move || {
        let filter = Filter { min_score, classes };
        Ok(collect::clips(Path::new(&results.source), &results, &filter, min_count.max(1), 1.0, &folder)?.len())
    })
    .await
}

#[tauri::command]
async fn export_dataset(results: Vec<Results>, format: String, folder: PathBuf) -> Result<usize, String> {
    blocking(move || collect::dataset(&results, format.parse()?, &folder)).await
}

#[tauri::command]
async fn read_project(path: PathBuf) -> Result<String, String> {
    blocking(move || {
        ensure!(path.extension().is_some_and(|e| e.eq_ignore_ascii_case("spotter")), "not a Spotter project");
        Ok(std::fs::read_to_string(path)?)
    })
    .await
}

#[derive(Serialize, Clone)]
struct LiveEvent {
    /// The frame as a JPEG data address.
    picture: String,
    width: u32,
    height: u32,
    time: f64,
    detections: Vec<Detection>,
}

#[tauri::command]
async fn cameras() -> Result<Vec<String>, String> {
    blocking(live::cameras).await
}

/// Runs until cancelled or the stream ends.
#[tauri::command]
async fn detect_live(
    app: AppHandle,
    state: State<'_, AppState>,
    source: String,
    model: String,
    device: Device,
    record: Option<PathBuf>,
    on_frame: Channel<LiveEvent>,
) -> Result<(), String> {
    let state = state.inner().clone();
    state.cancel.store(false, Ordering::Relaxed);
    blocking(move || {
        let model = find_model(&app, &model)?;
        state.with_engine(&model, device, |engine| {
            let mut stream = live::Live::open(&source, record.as_deref())?;
            let started = Instant::now();
            let mut tracker = tracker::Tracker::default();
            while !state.cancel.load(Ordering::Relaxed) {
                let Some(frame) = stream.next_frame()? else { continue };
                let time = started.elapsed().as_secs_f64();
                let mut detections = engine.detect(&media::model_input(&frame, model.input_side()), stream.width, stream.height)?;
                tracker.update(time, &mut detections, None);
                let mut jpeg = Vec::new();
                image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 75).encode_image(&frame)?;
                let picture = format!("data:image/jpeg;base64,{}", base64::engine::general_purpose::STANDARD.encode(jpeg));
                on_frame.send(LiveEvent { picture, width: stream.width, height: stream.height, time, detections })?;
            }
            Ok(())
        })
    })
    .await
}

#[derive(Serialize)]
struct Areas {
    zone: Option<areas::ZoneStats>,
    line: Option<areas::LineStats>,
}

#[tauri::command]
async fn area_stats(
    results: Results,
    min_score: f32,
    classes: Vec<String>,
    zone: Option<Vec<areas::Point>>,
    line: Option<[areas::Point; 2]>,
) -> Result<Areas, String> {
    blocking(move || {
        let filter = Filter { min_score, classes };
        Ok(Areas {
            zone: zone.map(|z| areas::zone(&results, &z, &filter)),
            line: line.map(|[a, b]| areas::line(&results, a, b, &filter)),
        })
    })
    .await
}

#[tauri::command]
async fn send_webhook(url: String, text: String, source: String, detections: serde_json::Value) -> Result<(), String> {
    let body = serde_json::json!({ "source": live::without_login(&source), "detections": detections });
    blocking(move || alert::webhook(&url, &alert::message(&text, body))).await
}

#[tauri::command]
async fn train_tools() -> Result<train::Tools, String> {
    blocking(train::tools).await
}

/// Runs until the model is ready, or until `cancel_job`.
#[tauri::command]
async fn train_model(
    state: State<'_, AppState>,
    dataset: PathBuf,
    name: String,
    epochs: Option<u32>,
    on_event: Channel<serde_json::Value>,
) -> Result<String, String> {
    let cancel = state.cancel.clone();
    cancel.store(false, Ordering::Relaxed);
    blocking(move || {
        // The window has already asked about the download, and about replacing a model.
        let job = train::Job { dataset: &dataset, name: &name, epochs, install: true, replace: false };
        train::run(&job, &cancel, |event| {
            let _ = on_event.send(event);
        })?;
        train::model_name(&name)
    })
    .await
}

/// The notices and licence texts shipped with the program.
#[tauri::command]
async fn licences(app: AppHandle) -> Result<String, String> {
    blocking(move || {
        let mut roots = vec![app.path().resource_dir()?];
        if cfg!(debug_assertions) {
            roots.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
        }
        let root = roots.iter().find(|r| r.join("THIRD_PARTY_NOTICES.md").exists()).ok_or_else(|| anyhow!("licence files are missing"))?;
        let mut text = std::fs::read_to_string(root.join("THIRD_PARTY_NOTICES.md"))?;
        let mut files: Vec<PathBuf> = std::fs::read_dir(root.join("licenses"))?.flatten().map(|e| e.path()).collect();
        files.sort();
        for file in files.iter().filter(|f| f.is_file()) {
            let name = file.file_name().unwrap_or_default().to_string_lossy();
            text.push_str(&format!("\n\n===== {name} =====\n\n{}", String::from_utf8_lossy(&std::fs::read(file)?)));
        }
        Ok(text)
    })
    .await
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            app_info,
            import_model,
            open_media,
            make_preview,
            detect_image,
            detect_video,
            cancel_job,
            pause_job,
            area_stats,
            licences,
            cameras,
            detect_live,
            send_webhook,
            export_image,
            export_video,
            save_text,
            store_read,
            store_write,
            store_delete,
            file_stamp,
            expand_paths,
            free_path,
            read_project,
            transfer_file,
            export_clips,
            export_dataset,
            train_tools,
            train_model
        ])
        .run(tauri::generate_context!())
        .expect("failed to start the application");
}
