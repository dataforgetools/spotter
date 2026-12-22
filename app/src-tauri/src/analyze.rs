//! Running a model over an image or video. Used by the window, command line and MCP server.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{anyhow, ensure, Result};
use image::RgbImage;

use crate::engine::{Detection, Device};
use crate::media::{self, Frames, Kind, MediaInfo};
use crate::models::Model;
use crate::results::{Filter, Frame, Object, Results, BOX_FORMAT};
use crate::tracker::{Picture, Tracker};

/// Which part of a job went wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Input,
    Inference,
    Output,
}

#[derive(Debug)]
pub struct Failure {
    pub stage: Stage,
    pub error: anyhow::Error,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#}", self.error)
    }
}

impl std::error::Error for Failure {}

fn at(stage: Stage) -> impl Fn(anyhow::Error) -> Failure {
    move |error| Failure { stage, error }
}

/// The frame rate a video is actually analysed at. A request of 0 means every frame.
pub fn effective_fps(requested: f64, info: &MediaInfo) -> f64 {
    if requested > 0.0 {
        requested.min(info.fps)
    } else {
        info.fps
    }
}

/// The part of a video to analyse, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Span {
    pub start: f64,
    pub end: Option<f64>,
}

impl Span {
    pub fn check(&self, duration: f64) -> Result<()> {
        ensure!(self.start >= 0.0 && self.start.is_finite(), "start must be 0 or more");
        ensure!(self.end.is_none_or(|e| e > self.start), "end must be after start");
        ensure!(duration <= 0.0 || self.start < duration, "start is past the end of the video ({duration:.1} s)");
        Ok(())
    }

    fn length(&self, duration: f64) -> f64 {
        (self.end.unwrap_or(duration).min(duration) - self.start).max(0.0)
    }
}

/// How to go through a video.
#[derive(Clone, Copy, Debug)]
pub struct Scan {
    pub fps: f64,
    pub span: Span,
    /// Frame size to decode: 640x640, or the source size for sliced detection.
    pub size: (u32, u32),
    /// Reuse the last detections while the picture does not change.
    pub skip_still: bool,
    /// The video's display size, which boxes are measured in.
    pub source: (u32, u32),
}

/// What to decode frames at for a given number of slices.
pub fn decode_size(slices: u32, info: &MediaInfo, side: u32) -> (u32, u32) {
    if slices < 2 {
        (side, side)
    } else {
        (info.width, info.height)
    }
}

/// A small grey copy for telling whether anything moved.
fn thumbnail(frame: &RgbImage) -> Vec<u8> {
    let (width, height) = frame.dimensions();
    let mut grey = Vec::with_capacity(160 * 160);
    for y in 0..160 {
        for x in 0..160 {
            let p = frame.get_pixel(x * width / 160, y * height / 160);
            grey.push(((p[0] as u32 + p[1] as u32 + p[2] as u32) / 3) as u8);
        }
    }
    grey
}

/// Fewer than one point in a thousand changed noticeably.
fn is_still(a: &[u8], b: &[u8]) -> bool {
    a.iter().zip(b).filter(|(a, b)| a.abs_diff(**b) > 24).count() < a.len() / 1000
}

/// Look again at least this often, in seconds, even if nothing seems to move.
const RECHECK: f64 = 2.0;

/// Feeds sampled video frames through `detect` and tracks objects across them.
/// Returns the number of frames and whether it was cancelled.
pub fn video(
    path: &Path,
    scan: Scan,
    cancel: &AtomicBool,
    mut detect: impl FnMut(&RgbImage) -> Result<Vec<Detection>>,
    mut on_frame: impl FnMut(f64, Vec<Detection>) -> Result<()>,
) -> Result<(u64, bool), Failure> {
    let Scan { fps, span, size, skip_still, source } = scan;
    let mut frames = Frames::open_part(path, fps, size.0, size.1, span.start, span.end).map_err(at(Stage::Input))?;
    let mut tracker = Tracker::default();
    // The last frame the model saw: its thumbnail, time and detections.
    let mut seen: Option<(Vec<u8>, f64, Vec<Detection>)> = None;
    let mut count = 0u64;
    while let Some(frame) = frames.next_frame().map_err(at(Stage::Input))? {
        if cancel.load(Ordering::Relaxed) {
            return Ok((count, true));
        }
        let time = span.start + count as f64 / fps;
        let thumb = skip_still.then(|| thumbnail(&frame));
        let unchanged = match (&thumb, &seen) {
            (Some(thumb), Some((last, when, _))) => time - when < RECHECK && is_still(thumb, last),
            _ => false,
        };
        let mut detections = match &seen {
            Some((_, _, previous)) if unchanged => previous.clone(),
            _ => {
                let found = detect(&frame).map_err(at(Stage::Inference))?;
                if let Some(thumb) = thumb {
                    seen = Some((thumb, time, found.clone()));
                }
                found
            }
        };
        tracker.update(time, &mut detections, Some(Picture { image: &frame, width: source.0, height: source.1 }));
        on_frame(time, detections).map_err(at(Stage::Output))?;
        count += 1;
    }
    if count == 0 && !cancel.load(Ordering::Relaxed) {
        return Err(at(Stage::Input)(anyhow!("no frames could be decoded from this video")));
    }
    Ok((count, false))
}

pub struct Options<'a> {
    pub model: &'a Model,
    /// Analysed frames per second of video; 0 for every frame.
    pub sample_fps: f64,
    pub filter: Filter,
    /// Ignored for images.
    pub span: Span,
    /// Tiles across the longer side for finding small objects; below 2 is off.
    pub slices: u32,
    pub skip_still: bool,
}

/// One analysed frame, as it is produced.
pub struct Step<'a> {
    pub info: &'a MediaInfo,
    pub device: Device,
    pub index: u64,
    /// Expected number of frames; an estimate for video.
    pub total: u64,
    pub frame: &'a Frame,
}

/// Analyses one file. `detect` receives the model's square input and the source size, and reports
/// which device ran it.
pub fn run(
    path: &Path,
    options: &Options,
    cancel: &AtomicBool,
    mut detect: impl FnMut(&RgbImage, u32, u32) -> Result<(Vec<Detection>, Device)>,
    mut on_frame: impl FnMut(Step) -> Result<()>,
) -> Result<Results, Failure> {
    let info = media::probe(path).map_err(at(Stage::Input))?;
    let label = |d: Detection| Object {
        label: options.model.labels.get(d.class_id as usize).cloned().unwrap_or_else(|| format!("class {}", d.class_id)),
        class_id: d.class_id,
        score: d.score,
        bbox: d.bbox,
        track_id: d.track_id,
    };
    let keep = |detections: Vec<Detection>| -> Vec<Object> {
        detections.into_iter().map(label).filter(|o| options.filter.keeps(o)).collect()
    };
    let mut results = Results {
        source: path.display().to_string(),
        width: info.width,
        height: info.height,
        model: options.model.id.clone(),
        device: Device::Cpu,
        sample_fps: 0.0,
        partial: false,
        start: None,
        end: None,
        threshold: (options.filter.min_score as f64 * 100.0).round() / 100.0,
        box_format: BOX_FORMAT.into(),
        frames: Vec::new(),
    };

    match info.kind {
        Kind::Image => {
            let picture = media::load_image(path).map_err(at(Stage::Input))?;
            let input = if options.slices < 2 { media::model_input(&picture, options.model.input_side()) } else { picture };
            let (detections, device) = detect(&input, info.width, info.height).map_err(at(Stage::Inference))?;
            results.device = device;
            let frame = Frame { time: 0.0, detections: keep(detections) };
            on_frame(Step { info: &info, device, index: 0, total: 1, frame: &frame }).map_err(at(Stage::Output))?;
            results.frames.push(frame);
        }
        Kind::Video => {
            let fps = effective_fps(options.sample_fps, &info);
            options.span.check(info.duration).map_err(at(Stage::Input))?;
            let total = (options.span.length(info.duration) * fps).round().max(1.0) as u64;
            results.start = (options.span.start > 0.0).then_some(options.span.start);
            results.end = options.span.end;
            results.sample_fps = options.sample_fps;
            let device = std::cell::Cell::new(Device::Cpu);
            let (_, cancelled) = video(
                path,
                Scan { fps, span: options.span, size: decode_size(options.slices, &info, options.model.input_side()), skip_still: options.skip_still, source: (info.width, info.height) },
                cancel,
                |frame| {
                    let (detections, used) = detect(frame, info.width, info.height)?;
                    device.set(used);
                    Ok(detections)
                },
                |time, detections| {
                    let frame = Frame { time, detections: keep(detections) };
                    let index = results.frames.len() as u64;
                    on_frame(Step { info: &info, device: device.get(), index, total, frame: &frame })?;
                    results.frames.push(frame);
                    Ok(())
                },
            )?;
            results.device = device.get();
            results.partial = cancelled;
        }
    }
    Ok(results)
}
