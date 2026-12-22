//! `spotter`: everything the window does, without the window.
//!
//! JSON goes to standard output; progress and messages go to standard error.

mod mcp;

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand, ValueEnum};
use serde_json::{json, Value};
use spotter_lib::analyze::{self, Options, Span, Stage, Step};
use spotter_lib::alert;
use spotter_lib::areas;
use spotter_lib::collect;
use spotter_lib::export::Style;
use spotter_lib::engine::{Device, Engine, SCORE_FLOOR};
use spotter_lib::live::{self, Live};
use spotter_lib::media;
use spotter_lib::tracker::Tracker;
use spotter_lib::train;
use spotter_lib::models::{self, Model};
use spotter_lib::results::{Filter, Object, Results, BOX_FORMAT};

const SCHEMA: &str = include_str!("../../../docs/results.schema.json");

const BAD_USAGE: u8 = 2;
const BAD_INPUT: u8 = 3;
const NO_MODEL: u8 = 4;
const INFERENCE: u8 = 5;

#[derive(Parser)]
#[command(name = "spotter", version, about = "Object detection for images and video, on this computer only")]
#[command(after_help = "Examples:
  spotter detect photo.jpg
  spotter detect clip.mp4 --summary --class person,car
  spotter detect clips/ --model m --out results.json
  spotter export clip.mp4 --results results.json --out annotated.mp4
  spotter mcp --allow C:\\Users\\me\\Videos

Exit codes: 0 success, 1 other error, 2 wrong arguments, 3 unreadable input,
4 model not found, 5 inference failed.")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Find objects in images, videos or folders of them
    Detect(Detect),
    /// Draw results onto the original file, or convert them to CSV / JSON
    Export(Export),
    /// Find the moments, or pictures, in saved results that contain something
    Search {
        /// JSON from `spotter detect` or the window
        results: PathBuf,
        #[arg(long = "class", value_delimiter = ',')]
        classes: Vec<String>,
        /// At least this many matching objects at once
        #[arg(long, default_value_t = 1)]
        min_count: usize,
        #[arg(long, default_value_t = 0.5)]
        min_score: f32,
        /// Copy the matching files into this folder
        #[arg(long, value_name = "FOLDER", conflicts_with = "move_to")]
        copy_to: Option<PathBuf>,
        /// Move the matching files into this folder
        #[arg(long, value_name = "FOLDER")]
        move_to: Option<PathBuf>,
    },
    /// Save the moments of a video that match as separate clips
    Clips {
        /// The video the results came from
        file: PathBuf,
        #[arg(long)]
        results: PathBuf,
        /// An existing folder for the clips
        #[arg(long)]
        out: PathBuf,
        #[arg(long = "class", value_delimiter = ',')]
        classes: Vec<String>,
        #[arg(long, default_value_t = 1)]
        min_count: usize,
        #[arg(long, default_value_t = 0.5)]
        min_score: f32,
        /// Seconds kept before and after each match
        #[arg(long, default_value_t = 1.0)]
        pad: f64,
    },
    /// Count what enters a zone or crosses a line, from saved results
    Areas {
        results: PathBuf,
        /// Corners as "x,y x,y x,y" in source pixels
        #[arg(long, value_parser = points, required_unless_present = "line")]
        zone: Option<Points>,
        /// Two ends as "x,y x,y"
        #[arg(long, value_parser = points)]
        line: Option<Points>,
        #[arg(long = "class", value_delimiter = ',')]
        classes: Vec<String>,
        #[arg(long, default_value_t = 0.5)]
        min_score: f32,
    },
    /// Train your own model on a COCO or YOLO folder of labelled pictures
    Train {
        dataset: PathBuf,
        /// What to call the new model
        #[arg(long)]
        name: String,
        /// Passes over the pictures; chosen from their number when not given
        #[arg(long)]
        epochs: Option<u32>,
        /// Download the training tools if they are missing (0.5 GB, or 3 GB for an NVIDIA card)
        #[arg(long)]
        install: bool,
        /// Replace a model of the same name
        #[arg(long)]
        force: bool,
    },
    /// Turn results into pictures and boxes for labelling or training
    Dataset {
        #[arg(long)]
        results: PathBuf,
        /// coco, yolo or voc
        #[arg(long, default_value = "yolo")]
        format: collect::Format,
        /// A new or empty folder
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 0.5)]
        min_score: f32,
    },
    /// Detect on a live stream or webcam, printing one JSON line per analysed frame
    Live {
        /// rtsp/http/https address, a video file (played in real time) or webcam:<name>
        source: String,
        /// Only print frames with at least --min-count objects of these classes
        #[arg(long = "class", value_delimiter = ',')]
        classes: Vec<String>,
        #[arg(long, default_value_t = 1)]
        min_count: usize,
        #[arg(long, default_value_t = 0.5)]
        min_score: f32,
        #[arg(long, default_value = "s")]
        model: String,
        #[arg(long, value_enum, default_value = "gpu")]
        device: DeviceArg,
        /// Stop after this long; otherwise runs until the stream ends
        #[arg(long)]
        seconds: Option<f64>,
        /// Also save the stream to a new .mkv or .ts file
        #[arg(long)]
        record: Option<PathBuf>,
        /// Program to run when a match begins; it gets the JSON line as its only argument
        #[arg(long)]
        exec: Option<PathBuf>,
        /// http(s) address to post to when a match of --class begins, at most every 30 seconds
        #[arg(long, requires = "classes")]
        webhook: Option<String>,
    },
    /// List the webcams that `live` can use
    Cameras,
    /// Analyse files as they arrive in a folder
    Watch {
        folder: PathBuf,
        /// Where each file's results are written, as <name>.json
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value_t = 5.0)]
        fps: f64,
        #[arg(long, default_value_t = 0.5)]
        min_score: f32,
        /// Analyse what is already there too
        #[arg(long)]
        existing: bool,
        /// Program to run after each file; it gets the results file as its only argument
        #[arg(long)]
        exec: Option<PathBuf>,
        /// http(s) address to post to after each file
        #[arg(long)]
        webhook: Option<String>,
    },
    /// List the available models and their classes
    Models,
    /// Show a file's size, duration and frame rate
    Info { file: PathBuf },
    /// Print the JSON schema of the results
    Schema,
    /// Serve AI agents over the Model Context Protocol (standard input and output)
    Mcp {
        /// A folder the agent may read and write; repeat for more
        #[arg(long = "allow", required = true, value_name = "FOLDER")]
        allow: Vec<PathBuf>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum DeviceArg {
    Gpu,
    Cpu,
}

#[derive(Args)]
struct Detect {
    /// Images, videos or folders (folders are not searched recursively)
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    /// s (fastest), m, l, x or an imported model; the default is the most accurate, x
    #[arg(long)]
    model: Option<String>,
    /// Falls back to the CPU if the GPU cannot run the model
    #[arg(long, value_enum, default_value = "gpu")]
    device: DeviceArg,
    /// Video frames to analyse per second; 0 means every frame
    #[arg(long, default_value_t = 5.0)]
    fps: f64,
    /// Analyse videos from this time: seconds, m:ss or h:mm:ss
    #[arg(long, value_parser = seconds)]
    start: Option<f64>,
    /// Analyse videos up to this time
    #[arg(long, value_parser = seconds)]
    end: Option<f64>,
    /// Also examine overlapping tiles, this many across (2 to 4), to find small objects; slower
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=4))]
    slices: u32,
    /// Do not re-run the model while a video's picture does not change
    #[arg(long)]
    skip_still: bool,
    /// Leave out detections scoring less than this (0.1 to 1)
    #[arg(long, default_value_t = 0.5)]
    min_score: f32,
    /// Only these classes, comma separated
    #[arg(long = "class", value_delimiter = ',')]
    classes: Vec<String>,
    /// Counts and time ranges per class instead of every box
    #[arg(long, conflicts_with = "jsonl")]
    summary: bool,
    /// One JSON object per line, written as each frame is analysed
    #[arg(long)]
    jsonl: bool,
    /// Write here instead of standard output
    #[arg(long)]
    out: Option<PathBuf>,
    /// Replace --out if it exists
    #[arg(long, requires = "out")]
    force: bool,
    /// No progress messages
    #[arg(long)]
    quiet: bool,
}

#[derive(Args)]
struct Export {
    /// The image or video the results came from
    file: PathBuf,
    /// JSON from `spotter detect` or the window
    #[arg(long)]
    results: PathBuf,
    /// .png / .jpg / .mp4 with boxes, or .csv / .json data
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 0.0)]
    min_score: f32,
    #[arg(long = "class", value_delimiter = ',')]
    classes: Vec<String>,
    /// Boxes without class names
    #[arg(long)]
    no_labels: bool,
    /// Add a corner panel counting the objects of each class
    #[arg(long)]
    legend: bool,
    /// Pixelate the detected objects instead of boxing them; check the result by eye
    #[arg(long)]
    blur: bool,
    /// Replace --out if it exists
    #[arg(long)]
    force: bool,
}

fn seconds(text: &str) -> Result<f64, String> {
    text.split(':')
        .try_fold(0.0, |total, part| part.parse::<f64>().ok().filter(|v| *v >= 0.0 && v.is_finite()).map(|v| total * 60.0 + v))
        .ok_or_else(|| "expected seconds, m:ss or h:mm:ss".into())
}

#[derive(Clone)]
struct Points(Vec<areas::Point>);

fn points(text: &str) -> Result<Points, String> {
    let bad = || "expected points like \"10,20 300,20 300,400\"".to_string();
    text.split_whitespace()
        .map(|pair| {
            let (x, y) = pair.split_once(',').ok_or_else(bad)?;
            Ok([x.parse().map_err(|_| bad())?, y.parse().map_err(|_| bad())?])
        })
        .collect::<Result<Vec<_>, String>>()
        .map(Points)
}

struct Error {
    code: u8,
    message: String,
}

fn fail(code: u8) -> impl Fn(anyhow::Error) -> Error {
    move |e| Error { code, message: format!("{e:#}") }
}

fn error(code: u8, message: impl Into<String>) -> Error {
    Error { code, message: message.into() }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        error(1, e.to_string())
    }
}

fn print(value: &Value) -> Result<(), Error> {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{}", serde_json::to_string_pretty(value).expect("JSON values serialize"))?;
    Ok(())
}

fn main() -> ExitCode {
    let done = match Cli::parse().command {
        Command::Detect(args) => detect(args),
        Command::Export(args) => export(args),
        Command::Models => list_models(),
        Command::Live { source, classes, min_count, min_score, model, device, seconds, record, exec, webhook } => {
            let watch = Watching { filter: filter_of(classes, min_score), min_count: min_count.max(1), exec, webhook };
            live_detect(&source, watch, &model, device, seconds, record.as_deref())
        }
        Command::Cameras => live::cameras().map_err(fail(1)).and_then(|c| print(&json!({ "cameras": c }))).map(|()| 0),
        Command::Watch { folder, out, model, fps, min_score, existing, exec, webhook } => {
            watch_folder(&folder, &out, model, fps, min_score, existing, exec, webhook)
        }
        Command::Search { results, classes, min_count, min_score, copy_to, move_to } => {
            let into = copy_to.map(|f| (f, false)).or(move_to.map(|f| (f, true)));
            search(&results, filter_of(classes, min_score), min_count.max(1), into)
        }
        Command::Clips { file, results, out, classes, min_count, min_score, pad } => read_results(&results, &file)
            .and_then(|r| collect::clips(&file, &r, &filter_of(classes, min_score), min_count.max(1), pad, &out).map_err(fail(1)))
            .and_then(|written| print(&json!({ "written": written })))
            .map(|()| 0),
        Command::Areas { results, zone, line, classes, min_score } => area_counts(&results, zone, line, filter_of(classes, min_score)),
        Command::Dataset { results, format, out, min_score } => dataset(&results, format, &out, min_score),
        Command::Train { dataset, name, epochs, install, force } => train_model(&dataset, &name, epochs, install, force),
        Command::Info { file } => info(&file),
        Command::Schema => writeln!(std::io::stdout(), "{}", SCHEMA.trim_end()).map(|()| 0).map_err(Error::from),
        Command::Mcp { allow } => mcp::serve(&allow).map(|()| 0).map_err(fail(1)),
    };
    match done {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("spotter: {}", e.message);
            ExitCode::from(e.code)
        }
    }
}

/// Progress goes to standard error; the new model is described on standard output.
fn train_model(dataset: &Path, name: &str, epochs: Option<u32>, install: bool, force: bool) -> Result<u8, Error> {
    let job = train::Job { dataset, name, epochs, install, replace: force };
    let mut finished = json!({});
    train::run(&job, &AtomicBool::new(false), |event| {
        if event["stage"] == "done" {
            finished = event;
        } else {
            eprintln!("{event}");
        }
    })
    .map_err(fail(1))?;
    print(&finished)?;
    Ok(0)
}

fn all_models() -> Vec<Model> {
    models::list(&models::default_dirs())
}

fn list_models() -> Result<u8, Error> {
    let models: Vec<Value> =
        all_models().iter().map(|m| json!({"id": m.id, "name": m.name, "classes": m.labels, "path": m.path})).collect();
    print(&json!({ "models": models }))?;
    Ok(0)
}

fn info(file: &Path) -> Result<u8, Error> {
    if !file.is_file() {
        return Err(error(BAD_INPUT, format!("no such file: {}", file.display())));
    }
    let info = media::probe(file).map_err(fail(BAD_INPUT))?;
    let mut value = serde_json::to_value(info).map_err(|e| error(1, e.to_string()))?;
    value["source"] = json!(absolute(file));
    value["bytes"] = json!(std::fs::metadata(file)?.len());
    print(&value)?;
    Ok(0)
}

fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.into())
}

/// Folders become the media files inside them.
fn expand(inputs: &[PathBuf]) -> Result<Vec<PathBuf>, Error> {
    let mut files = Vec::new();
    for input in inputs {
        if input.is_dir() {
            let found = media::list_folder(input).map_err(fail(BAD_INPUT))?;
            if found.is_empty() {
                eprintln!("spotter: no images or videos in {}", input.display());
            }
            files.extend(found.iter().map(|p| absolute(p)));
        } else {
            files.push(absolute(input));
        }
    }
    if files.is_empty() {
        return Err(error(BAD_INPUT, "nothing to analyse"));
    }
    Ok(files)
}

/// Lower-cased class names, checked against what the model knows.
fn check_classes(classes: &[String], model: &Model) -> Result<Vec<String>, Error> {
    classes
        .iter()
        .map(|c| c.trim().to_lowercase())
        .filter(|c| !c.is_empty())
        .map(|c| {
            if model.labels.iter().any(|l| l.to_lowercase() == c) {
                Ok(c)
            } else {
                Err(error(BAD_USAGE, format!("{} has no class \"{c}\"; see `spotter models`", model.id)))
            }
        })
        .collect()
}

/// Shows progress on stderr: a live line on a terminal, otherwise an occasional one.
struct Progress {
    quiet: bool,
    live: bool,
    last: Instant,
}

impl Progress {
    fn new(quiet: bool) -> Self {
        Progress { quiet, live: std::io::stderr().is_terminal(), last: Instant::now() }
    }

    fn step(&mut self, name: &str, step: &Step) {
        let every = if self.live { Duration::from_millis(200) } else { Duration::from_secs(10) };
        if self.quiet || step.total <= 1 || self.last.elapsed() < every {
            return;
        }
        self.last = Instant::now();
        let line = format!("{name}: frame {} of ~{}", step.index + 1, step.total);
        if self.live {
            eprint!("\r{line}\x1b[K");
        } else {
            eprintln!("{line}");
        }
    }

    fn finish(&self, message: &str) {
        if !self.quiet {
            eprintln!("{}{message}", if self.live { "\r\x1b[K" } else { "" });
        }
    }
}

fn detect(args: Detect) -> Result<u8, Error> {
    if !(args.fps >= 0.0 && args.fps.is_finite()) {
        return Err(error(BAD_USAGE, "--fps must be 0 or more"));
    }
    if !(SCORE_FLOOR..=1.0).contains(&args.min_score) {
        return Err(error(BAD_USAGE, format!("--min-score must be between {SCORE_FLOOR} and 1")));
    }
    let available = all_models();
    let model = &pick_model(&available, args.model.as_deref())?;
    let filter = Filter { min_score: args.min_score, classes: check_classes(&args.classes, model)? };
    let files = expand(&args.inputs)?;
    let span = Span { start: args.start.unwrap_or(0.0), end: args.end };
    span.check(0.0).map_err(fail(BAD_USAGE))?;

    if let Some(out) = &args.out {
        if out.exists() && !args.force {
            return Err(error(1, format!("{} already exists (use --force to replace it)", out.display())));
        }
        if files.iter().any(|f| media::same_file(f, out)) {
            return Err(error(BAD_USAGE, "--out must not be one of the inputs"));
        }
    }

    let device = match args.device {
        DeviceArg::Gpu => Device::Gpu,
        DeviceArg::Cpu => Device::Cpu,
    };
    let mut engine = Engine::load(&model, device).map_err(fail(INFERENCE))?;

    // Lines are written as they are produced; a JSON document only at the end.
    let mut lines: Option<Box<dyn Write>> = match (&args.out, args.jsonl) {
        (Some(out), true) => Some(Box::new(std::fs::File::create(out)?)),
        (None, true) => Some(Box::new(std::io::stdout())),
        _ => None,
    };

    let options = Options { model, sample_fps: args.fps, filter, span, slices: args.slices, skip_still: args.skip_still };
    let cancel = AtomicBool::new(false);
    let mut entries = Vec::new();
    let mut code = 0;
    for file in &files {
        let source = file.display().to_string();
        let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| source.clone());
        let mut progress = Progress::new(args.quiet);
        let outcome = if file.is_file() {
            analyze::run(
                file,
                &options,
                &cancel,
                |frame, width, height| Ok((engine.detect_frame(frame, width, height, args.slices)?, engine.device)),
                |step| {
                    if let Some(out) = &mut lines {
                        if step.index == 0 {
                            let header = json!({
                                "type": "source", "source": source, "width": step.info.width, "height": step.info.height,
                                "model": model.id, "device": step.device, "threshold": options.filter.min_score,
                                "box_format": BOX_FORMAT,
                            });
                            writeln!(out, "{header}")?;
                        }
                        let line = json!({
                            "type": "frame", "source": source, "time": step.frame.time,
                            "detections": step.frame.detections,
                        });
                        writeln!(out, "{line}")?;
                        out.flush()?;
                    }
                    progress.step(&name, &step);
                    Ok(())
                },
            )
        } else {
            Err(analyze::Failure { stage: Stage::Input, error: anyhow::anyhow!("no such file") })
        };

        match outcome {
            Ok(results) => {
                progress.finish(&format!("{name}: {} frame(s) analysed", results.frames.len()));
                if let Some(out) = &mut lines {
                    writeln!(out, "{}", json!({"type": "done", "source": source, "frames": results.frames.len()}))?;
                } else {
                    entries.push(entry(&results, args.summary, &options.filter));
                }
            }
            Err(failure) => {
                progress.finish(&format!("{name}: {failure}"));
                if args.quiet {
                    eprintln!("spotter: {source}: {failure}");
                }
                code = match failure.stage {
                    Stage::Input => BAD_INPUT,
                    Stage::Inference => INFERENCE,
                    // Nobody is reading the output any more.
                    Stage::Output => return Err(error(1, failure.to_string())),
                };
                let record = json!({"source": source, "error": failure.to_string()});
                if let Some(out) = &mut lines {
                    let mut record = record;
                    record["type"] = json!("error");
                    writeln!(out, "{record}")?;
                } else {
                    entries.push(record);
                }
            }
        }
    }

    if lines.is_none() {
        let document = json!({ "results": entries });
        match &args.out {
            Some(out) => std::fs::write(out, serde_json::to_string_pretty(&document).expect("JSON values serialize"))?,
            None => print(&document)?,
        }
    }
    Ok(code)
}

/// One file's part of the output document.
fn entry(results: &Results, summary: bool, filter: &Filter) -> Value {
    let mut value = serde_json::to_value(results).expect("results serialize");
    if summary {
        value["frames_analysed"] = json!(results.frames.len());
        value["classes"] = json!(results.summary(filter));
        value.as_object_mut().expect("results are an object").remove("frames");
    }
    value
}

fn pick_model(available: &[Model], asked: Option<&str>) -> Result<Model, Error> {
    let chosen = match asked {
        Some(id) => models::resolve(available, id),
        None => models::preferred(available).cloned(),
    };
    chosen.ok_or_else(|| {
        let ids: Vec<&str> = available.iter().map(|m| m.id.as_str()).collect();
        error(NO_MODEL, format!("model \"{}\" not found; available: {}", asked.unwrap_or("any"), ids.join(", ")))
    })
}

fn run_hook(program: &Path, argument: &std::ffi::OsStr) {
    if let Err(e) = std::process::Command::new(program).arg(argument).stdin(std::process::Stdio::null()).status() {
        eprintln!("spotter: could not run {}: {e}", program.display());
    }
}

fn post(url: &str, body: &Value) {
    if let Err(e) = alert::webhook(url, body) {
        eprintln!("spotter: {e:#}");
    }
}

struct Watching {
    filter: Filter,
    min_count: usize,
    exec: Option<PathBuf>,
    webhook: Option<String>,
}

fn live_detect(source: &str, watch: Watching, model: &str, device: DeviceArg, seconds: Option<f64>, record: Option<&Path>) -> Result<u8, Error> {
    if let Some(url) = &watch.webhook {
        alert::check(url).map_err(fail(BAD_INPUT))?;
    }
    let available = all_models();
    let model = pick_model(&available, Some(model))?;
    check_classes(&watch.filter.classes, &model)?;
    let device = match device {
        DeviceArg::Gpu => Device::Gpu,
        DeviceArg::Cpu => Device::Cpu,
    };
    let mut engine = Engine::load(&model, device).map_err(fail(INFERENCE))?;
    let mut stream = Live::open(source, record).map_err(fail(BAD_INPUT))?;
    let started = Instant::now();
    let mut tracker = Tracker::default();
    let mut matching = false;
    let mut limit = alert::Limit::default();
    // Posting happens aside, so a slow server does not hold up detection.
    let mut posts = Vec::new();
    let mut out = std::io::stdout();
    while seconds.is_none_or(|s| started.elapsed().as_secs_f64() < s) {
        let frame = match stream.next_frame() {
            Ok(Some(frame)) => frame,
            Ok(None) => continue,
            // The end of a stream is how this normally finishes.
            Err(e) => {
                eprintln!("spotter: {e}");
                break;
            }
        };
        let time = started.elapsed().as_secs_f64();
        let mut found = engine.detect(&media::model_input(&frame, model.input_side()), stream.width, stream.height).map_err(fail(INFERENCE))?;
        tracker.update(time, &mut found, None);
        let detections: Vec<Object> = found
            .into_iter()
            .map(|d| Object {
                label: model.labels.get(d.class_id as usize).cloned().unwrap_or_default(),
                class_id: d.class_id,
                score: d.score,
                bbox: d.bbox,
                track_id: d.track_id,
            })
            .filter(|o| watch.filter.keeps(o))
            .collect();
        let now = detections.len() >= watch.min_count;
        // With no classes asked for, every frame is reported.
        if now || watch.filter.classes.is_empty() {
            let line = json!({ "time": time, "width": stream.width, "height": stream.height, "detections": detections }).to_string();
            writeln!(out, "{line}")?;
            out.flush()?;
            if now && !matching {
                if let Some(program) = &watch.exec {
                    run_hook(program, line.as_ref());
                }
                if let Some(url) = watch.webhook.clone().filter(|_| limit.allow()) {
                    let text = format!("Spotter: {} seen ({})", watch.filter.classes.join(", "), detections.len());
                    let body = alert::message(&text, json!({ "source": live::without_login(source), "time": time, "detections": detections }));
                    posts.push(std::thread::spawn(move || post(&url, &body)));
                }
            }
        }
        matching = now;
    }
    for sending in posts {
        let _ = sending.join();
    }
    Ok(0)
}

fn watch_folder(folder: &Path, out: &Path, model: Option<String>, fps: f64, min_score: f32, existing: bool, exec: Option<PathBuf>, webhook: Option<String>) -> Result<u8, Error> {
    if let Some(url) = &webhook {
        alert::check(url).map_err(fail(BAD_INPUT))?;
    }
    if !folder.is_dir() {
        return Err(error(BAD_INPUT, format!("{} is not a folder", folder.display())));
    }
    std::fs::create_dir_all(out)?;
    let available = all_models();
    let model = pick_model(&available, model.as_deref())?;
    let mut engine = Engine::load(&model, Device::Gpu).map_err(fail(INFERENCE))?;
    let options = Options { model: &model, sample_fps: fps.max(0.0), filter: Filter { min_score, classes: vec![] }, span: Span::default(), slices: 0, skip_still: false };
    let list = || media::list_folder(folder).map_err(fail(BAD_INPUT));
    let mut done: std::collections::HashSet<PathBuf> = if existing { Default::default() } else { list()?.into_iter().collect() };
    // A file is ready once its size stops changing between two looks.
    let mut sizes: std::collections::HashMap<PathBuf, u64> = Default::default();
    eprintln!("spotter: watching {}; press Ctrl+C to stop", folder.display());
    loop {
        for file in list()? {
            if done.contains(&file) {
                continue;
            }
            let size = std::fs::metadata(&file).map(|m| m.len()).unwrap_or(0);
            if size == 0 || sizes.insert(file.clone(), size) != Some(size) {
                continue;
            }
            let outcome = analyze::run(
                &absolute(&file),
                &options,
                &AtomicBool::new(false),
                |frame, width, height| Ok((engine.detect(frame, width, height)?, engine.device)),
                |_| Ok(()),
            );
            done.insert(file.clone());
            match outcome {
                Ok(results) => {
                    let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    let target = collect::free_path(out, &name, "json");
                    std::fs::write(&target, serde_json::to_string_pretty(&results).expect("results serialize"))?;
                    print(&json!({ "source": results.source, "results": absolute(&target) }))?;
                    if let Some(program) = &exec {
                        run_hook(program, absolute(&target).as_os_str());
                    }
                    if let Some(url) = &webhook {
                        let body = json!({ "source": results.source, "results": absolute(&target) });
                        post(url, &alert::message(&format!("Spotter analysed {name}"), body));
                    }
                }
                Err(e) => eprintln!("spotter: {}: {e}", file.display()),
            }
        }
        std::thread::sleep(Duration::from_secs(2));
    }
}

fn filter_of(classes: Vec<String>, min_score: f32) -> Filter {
    Filter { min_score, classes: classes.iter().map(|c| c.trim().to_lowercase()).filter(|c| !c.is_empty()).collect() }
}

/// Every result with frames in a file.
fn all_results(path: &Path) -> Result<Vec<Results>, Error> {
    entries(path)?
        .into_iter()
        .filter(|e| e.get("frames").is_some())
        .map(|e| serde_json::from_value(e).map_err(|e| error(BAD_INPUT, format!("not Spotter results: {e}"))))
        .collect()
}

fn search(path: &Path, filter: Filter, min_count: usize, into: Option<(PathBuf, bool)>) -> Result<u8, Error> {
    if let Some((folder, _)) = &into {
        std::fs::create_dir_all(folder)?;
    }
    let mut matches = Vec::new();
    for results in all_results(path)? {
        let ranges = results.find(&filter, min_count);
        if ranges.is_empty() {
            continue;
        }
        let mut found = json!({ "source": results.source, "ranges": ranges });
        if let Some((folder, remove)) = &into {
            found["now_at"] = json!(collect::transfer(Path::new(&results.source), folder, *remove).map_err(fail(1))?);
        }
        matches.push(found);
    }
    print(&json!({ "matches": matches }))?;
    Ok(0)
}

fn area_counts(path: &Path, zone: Option<Points>, line: Option<Points>, filter: Filter) -> Result<u8, Error> {
    if zone.as_ref().is_some_and(|z| z.0.len() < 3) || line.as_ref().is_some_and(|l| l.0.len() != 2) {
        return Err(error(BAD_USAGE, "a zone needs at least three points and a line exactly two"));
    }
    let entries: Vec<Value> = all_results(path)?
        .iter()
        .map(|r| {
            let mut entry = json!({ "source": r.source });
            if let Some(zone) = &zone {
                entry["zone"] = json!(areas::zone(r, &zone.0, &filter));
            }
            if let Some(line) = &line {
                entry["line"] = json!(areas::line(r, line.0[0], line.0[1], &filter));
            }
            entry
        })
        .collect();
    print(&json!({ "results": entries }))?;
    Ok(0)
}

fn dataset(path: &Path, format: collect::Format, out: &Path, min_score: f32) -> Result<u8, Error> {
    let filter = Filter { min_score, classes: Vec::new() };
    let results: Vec<Results> = all_results(path)?.iter().map(|r| r.filtered(&filter)).collect();
    let pictures = collect::dataset(&results, format, out).map_err(fail(1))?;
    print(&json!({ "pictures": pictures, "folder": absolute(out) }))?;
    Ok(0)
}

/// The results in a `detect` document, or the single one in a window export.
fn entries(path: &Path) -> Result<Vec<Value>, Error> {
    let text = std::fs::read_to_string(path).map_err(|e| error(BAD_INPUT, format!("{}: {e}", path.display())))?;
    let mut document: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
        .map_err(|e| error(BAD_INPUT, format!("{} is not JSON: {e}", path.display())))?;
    Ok(match document.get_mut("results").map(Value::take) {
        Some(Value::Array(entries)) => entries,
        _ => vec![document],
    })
}

/// Picks the results for `file` out of a `detect` document or a single result.
fn read_results(path: &Path, file: &Path) -> Result<Results, Error> {
    let mut entries = entries(path)?;
    let index = entries
        .iter()
        .position(|e| e["source"].as_str().is_some_and(|s| media::same_file(Path::new(s), file)))
        // A lone result still applies if the file has been moved since.
        .or((entries.len() == 1).then_some(0))
        .ok_or_else(|| error(BAD_INPUT, format!("{} has no results for {}", path.display(), file.display())))?;
    let entry = entries.swap_remove(index);
    if entry.get("frames").is_none() {
        return Err(error(BAD_INPUT, "these results have no frames; run detect without --summary"));
    }
    serde_json::from_value(entry).map_err(|e| error(BAD_INPUT, format!("{} is not a Spotter result: {e}", path.display())))
}

fn export(args: Export) -> Result<u8, Error> {
    if !args.file.is_file() {
        return Err(error(BAD_INPUT, format!("no such file: {}", args.file.display())));
    }
    if args.out.exists() && !args.force {
        return Err(error(1, format!("{} already exists (use --force to replace it)", args.out.display())));
    }
    let results = read_results(&args.results, &args.file)?;
    let info = media::probe(&args.file).map_err(fail(BAD_INPUT))?;
    if (info.width, info.height) != (results.width, results.height) {
        return Err(error(BAD_INPUT, "these results are for a file of a different size"));
    }
    let classes = args.classes.iter().map(|c| c.trim().to_lowercase()).filter(|c| !c.is_empty()).collect();
    let results = results.filtered(&Filter { min_score: args.min_score, classes });

    let style = Style { labels: !args.no_labels, legend: args.legend, blur: args.blur };
    let live = std::io::stderr().is_terminal();
    results
        .export(&args.file, &args.out, style, args.force, &AtomicBool::new(false), |fraction| {
            if live {
                eprint!("\rexporting: {:.0}%\x1b[K", fraction * 100.0);
            }
        })
        .map_err(fail(1))?;
    if live {
        eprint!("\r\x1b[K");
    }
    print(&json!({ "written": absolute(&args.out) }))?;
    Ok(0)
}
