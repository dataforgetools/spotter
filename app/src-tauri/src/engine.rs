//! Inference with ONNX Runtime: RT-DETR, and OWL models that look for typed phrases.
//!
//! For RT-DETR, expects a model exported by the upstream `tools/export_onnx.py`:
//! inputs `images` [N,3,640,640] in 0..1 and `orig_target_sizes` [N,2] as (width, height),
//! outputs `labels`, `boxes` (x1,y1,x2,y2 in source pixels) and `scores`. No NMS is needed.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{anyhow, ensure, Result};
use image::{imageops::FilterType, RgbImage};
use ort::{environment::Environment, ep, session::{builder::GraphOptimizationLevel, Session}, value::Tensor};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::models::Model;

pub const SIZE: u32 = 640;
/// Detections below this are dropped; the UI filters upwards from here.
pub const SCORE_FLOOR: f32 = 0.1;
const REPEAT_OVERLAP: f32 = 0.7;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    Gpu,
    Cpu,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Detection {
    pub class_id: u32,
    pub score: f32,
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    /// The same object across video frames; absent for images and weak detections.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_id: Option<u32>,
}

pub struct Engine {
    session: Session,
    pub device: Device,
    /// The side of the square picture the model looks at.
    size: u32,
    /// The typed phrases, ready for an OWL model; `None` for RT-DETR.
    open: Option<Prompt>,
}

/// Token ids and attention mask, `count` rows of `PROMPT_LENGTH`.
struct Prompt {
    ids: Vec<i64>,
    mask: Vec<i64>,
    count: usize,
    /// OWLv2 pads pictures to a square; OWL-ViT stretches them.
    padded: bool,
}

const PROMPT_LENGTH: usize = 16;
/// OWL models score low: a clear match is often 0.2. This raw score is shown as 0.5.
const OPEN_HALF: f32 = 0.15;
const OPEN_OVERLAP: f32 = 0.5;

impl Prompt {
    fn new(model: &Model) -> Result<Self> {
        let file = model.path.with_file_name("clip-tokenizer.json");
        let tokenizer = Tokenizer::from_file(&file).map_err(|e| anyhow!("could not read {}: {e}", file.display()))?;
        let (mut ids, mut mask) = (Vec::new(), Vec::new());
        for phrase in &model.labels {
            let encoded = tokenizer.encode(format!("a photo of a {phrase}"), true).map_err(|e| anyhow!("{e}"))?;
            let mut tokens: Vec<i64> = encoded.get_ids().iter().map(|&t| t as i64).collect();
            if tokens.len() > PROMPT_LENGTH {
                // The end marker must stay last.
                let end = tokens[tokens.len() - 1];
                tokens.truncate(PROMPT_LENGTH - 1);
                tokens.push(end);
            }
            let used = tokens.len();
            tokens.resize(PROMPT_LENGTH, 0);
            ids.extend(tokens);
            mask.extend((0..PROMPT_LENGTH).map(|i| (i < used) as i64));
        }
        Ok(Prompt { ids, mask, count: model.labels.len(), padded: model.id.starts_with("find-accurate:") })
    }
}

/// The DLLs ship in `runtime/` beside the executable; development builds use the source tree.
fn runtime_dir() -> Result<PathBuf> {
    let beside = std::env::current_exe()?.parent().map(|d| d.join("runtime"));
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime");
    beside
        .into_iter()
        .chain([source])
        .find(|d| d.join("onnxruntime.dll").exists())
        .ok_or_else(|| anyhow!("onnxruntime.dll is missing; run `python scripts/fetch_runtime.py`"))
}

/// ONNX Runtime wants one shared environment per process.
fn environment() -> Result<&'static Environment> {
    static ENVIRONMENT: OnceLock<Environment> = OnceLock::new();
    if let Some(environment) = ENVIRONMENT.get() {
        return Ok(environment);
    }
    let dir = runtime_dir()?;
    // The C++ runtime ONNX Runtime links against, for machines that do not have it installed.
    for name in ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll"] {
        let bundled = dir.join(name);
        if bundled.exists() {
            ort::util::preload_dylib(bundled).map_err(|e| anyhow!("could not load {name}: {e}"))?;
        }
    }
    // Windows ships an older DirectML.dll in System32; load ours first so it is the one used.
    ort::util::preload_dylib(dir.join("DirectML.dll")).map_err(|e| anyhow!("could not load DirectML: {e}"))?;
    let created = ort::init_from(dir.join("onnxruntime.dll"))
        .map_err(|e| anyhow!("could not load ONNX Runtime: {e}"))?
        .build()
        .map_err(|e| anyhow!("{e}"))?;
    Ok(ENVIRONMENT.get_or_init(|| created))
}

fn session(model: &Path, device: Device, half_precision: bool) -> Result<Session> {
    let err = |e: &dyn std::fmt::Display| anyhow!("{e}");
    let mut builder = Session::builder(environment()?).map_err(|e| err(&e))?;
    if device == Device::Gpu {
        // DirectML requires sequential execution without memory patterns.
        builder = builder
            .with_memory_pattern(false)
            .map_err(|e| err(&e))?
            .with_parallel_execution(false)
            .map_err(|e| err(&e))?
            .with_execution_providers([ep::DirectML::default().build().error_on_failure()])
            .map_err(|e| err(&e))?;
    } else if half_precision {
        // ONNX Runtime's fuller rewrites fail to load these on the CPU.
        builder = builder.with_optimization_level(GraphOptimizationLevel::Level1).map_err(|e| err(&e))?;
    }
    builder.commit_from_file(model).map_err(|e| err(&e))
}

impl Engine {
    /// Loads a model, falling back to the CPU if the GPU cannot run it.
    pub fn load(model: &Model, device: Device) -> Result<Self> {
        let size = model.input_side();
        let prompt = || model.is_open().then(|| Prompt::new(model)).transpose();
        if device == Device::Gpu {
            let attempt = session(&model.path, Device::Gpu, model.is_open()).and_then(|session| {
                let mut engine = Engine { session, device: Device::Gpu, size, open: prompt()? };
                // Some operators only fail once executed, so run one blank frame.
                engine.detect(&RgbImage::new(size, size), size, size)?;
                Ok(engine)
            });
            match attempt {
                Ok(engine) => return Ok(engine),
                Err(e) => eprintln!("GPU unavailable, using CPU: {e}"),
            }
        }
        let session = session(&model.path, Device::Cpu, model.is_open())?;
        let needed: &[&str] = if model.is_open() { &["input_ids", "pixel_values", "attention_mask"] } else { &["images", "orig_target_sizes"] };
        ensure!(
            needed.iter().all(|name| session.inputs().iter().any(|i| i.name() == *name)),
            "not a usable model: expected inputs {}",
            needed.join(", ")
        );
        Ok(Engine { session, device: Device::Cpu, size, open: prompt()? })
    }

    /// With `slices` of 2 or more, `frame` is the picture at its own size and is also examined in
    /// overlapping tiles, `slices` across the longer side, which finds smaller objects. Otherwise
    /// `frame` is already stretched to the model's input size.
    pub fn detect_frame(&mut self, frame: &RgbImage, width: u32, height: u32, slices: u32) -> Result<Vec<Detection>> {
        if slices < 2 {
            return self.detect(frame, width, height);
        }
        let side = self.size;
        let stretch = |image: &RgbImage| image::imageops::resize(image, side, side, FilterType::Triangle);
        let mut found = self.detect(&stretch(frame), width, height)?;
        for [x, y, w, h] in tiles(width, height, slices) {
            let tile = image::imageops::crop_imm(frame, x, y, w, h).to_image();
            for mut d in self.detect(&stretch(&tile), w, h)? {
                // A box cut off by a tile edge inside the picture is left to the neighbouring tile.
                let [x1, y1, x2, y2] = d.bbox;
                let cut = (x > 0 && x1 < 2.0) || (y > 0 && y1 < 2.0) || (x + w < width && x2 > w as f32 - 2.0) || (y + h < height && y2 > h as f32 - 2.0);
                if !cut {
                    d.bbox = [x1 + x as f32, y1 + y as f32, x2 + x as f32, y2 + y as f32];
                    found.push(d);
                }
            }
        }
        Ok(merge(found, 0.55, 0.8))
    }

    /// `frame` must already be stretched to the input size. `width`/`height` are the source size.
    pub fn detect(&mut self, frame: &RgbImage, width: u32, height: u32) -> Result<Vec<Detection>> {
        ensure!(frame.dimensions() == (self.size, self.size), "frame must be {0}x{0}", self.size);
        if self.open.is_some() {
            return self.detect_open(frame, width, height);
        }
        let n = (SIZE * SIZE) as usize;
        let mut chw = vec![0f32; 3 * n];
        for (i, pixel) in frame.pixels().enumerate() {
            for c in 0..3 {
                chw[c * n + i] = pixel[c] as f32 / 255.0;
            }
        }
        let images = Tensor::from_array(([1usize, 3, SIZE as usize, SIZE as usize], chw))?;
        let sizes = Tensor::from_array(([1usize, 2], vec![width as i64, height as i64]))?;
        let outputs = self
            .session
            .run(ort::inputs!["images" => images, "orig_target_sizes" => sizes])?;
        let (_, labels) = outputs["labels"].try_extract_tensor::<i64>()?;
        let (_, boxes) = outputs["boxes"].try_extract_tensor::<f32>()?;
        let (_, scores) = outputs["scores"].try_extract_tensor::<f32>()?;

        let (w, h) = (width as f32, height as f32);
        let found = scores
            .iter()
            .enumerate()
            .filter(|(_, &score)| score >= SCORE_FLOOR)
            .map(|(i, &score)| {
                let b = &boxes[i * 4..i * 4 + 4];
                Detection {
                    class_id: labels[i] as u32,
                    score,
                    track_id: None,
                    bbox: [b[0].clamp(0.0, w), b[1].clamp(0.0, h), b[2].clamp(0.0, w), b[3].clamp(0.0, h)],
                }
            })
            .collect();
        // Now and then the model reports one object twice. Only near-identical boxes are dropped here.
        Ok(merge(found, REPEAT_OVERLAP, f32::INFINITY))
    }

    /// An OWL model scores every patch of the picture against every phrase.
    fn detect_open(&mut self, frame: &RgbImage, width: u32, height: u32) -> Result<Vec<Detection>> {
        let prompt = self.open.as_ref().expect("checked by the caller");
        let side = self.size as usize;
        let longer = width.max(height) as f32;
        // Boxes come back as fractions of this area of the source.
        let (across, down) = if prompt.padded { (longer, longer) } else { (width as f32, height as f32) };
        let picture = if prompt.padded {
            // Undo the stretch, and put the picture at the top left of a grey square.
            let fit = |v: u32| ((v as f32 / longer * side as f32).round() as u32).max(1);
            let small = image::imageops::resize(frame, fit(width), fit(height), FilterType::Triangle);
            let mut square = RgbImage::from_pixel(self.size, self.size, image::Rgb([128; 3]));
            image::imageops::replace(&mut square, &small, 0, 0);
            square
        } else {
            frame.clone()
        };
        const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
        const DEVIATION: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];
        let n = side * side;
        let mut chw = vec![0f32; 3 * n];
        for (i, pixel) in picture.pixels().enumerate() {
            for c in 0..3 {
                chw[c * n + i] = (pixel[c] as f32 / 255.0 - MEAN[c]) / DEVIATION[c];
            }
        }
        let count = prompt.count;
        let ids = Tensor::from_array(([count, PROMPT_LENGTH], prompt.ids.clone()))?;
        let mask = Tensor::from_array(([count, PROMPT_LENGTH], prompt.mask.clone()))?;
        let pixels = Tensor::from_array(([1usize, 3, side, side], chw))?;
        let outputs = self.session.run(ort::inputs!["input_ids" => ids, "pixel_values" => pixels, "attention_mask" => mask])?;
        let (_, logits) = outputs["logits"].try_extract_tensor::<f32>()?;
        let (_, boxes) = outputs["pred_boxes"].try_extract_tensor::<f32>()?;

        let (w, h) = (width as f32, height as f32);
        let mut found = Vec::new();
        for (patch, scores) in logits.chunks_exact(count).enumerate() {
            let (class, logit) = scores.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).expect("at least one phrase");
            let raw = 1.0 / (1.0 + (-logit).exp());
            let score = raw / (raw + OPEN_HALF);
            if score < SCORE_FLOOR {
                continue;
            }
            let [cx, cy, bw, bh] = [0, 1, 2, 3].map(|i| boxes[patch * 4 + i]);
            let bbox = [
                ((cx - bw / 2.0) * across).clamp(0.0, w),
                ((cy - bh / 2.0) * down).clamp(0.0, h),
                ((cx + bw / 2.0) * across).clamp(0.0, w),
                ((cy + bh / 2.0) * down).clamp(0.0, h),
            ];
            // In the grey border there is nothing to see.
            if bbox[2] - bbox[0] >= 1.0 && bbox[3] - bbox[1] >= 1.0 {
                found.push(Detection { class_id: class as u32, score, bbox, track_id: None });
            }
        }
        // Neighbouring patches report the same object.
        Ok(merge(found, OPEN_OVERLAP, f32::INFINITY))
    }
}

/// Overlapping `[x, y, width, height]` squares-ish covering the picture, `across` on the longer side.
fn tiles(width: u32, height: u32, across: u32) -> Vec<[u32; 4]> {
    const OVERLAP: f32 = 0.2;
    let longer = width.max(height) as f32;
    let side = (longer / (across as f32 - (across as f32 - 1.0) * OVERLAP)).ceil() as u32;
    let starts = |length: u32| -> Vec<u32> {
        if length <= side {
            return vec![0];
        }
        let count = ((length - side) as f32 / (side as f32 * (1.0 - OVERLAP))).ceil() as u32 + 1;
        (0..count).map(|i| ((length - side) as u64 * i as u64 / (count - 1) as u64) as u32).collect()
    };
    let mut tiles = Vec::new();
    for y in starts(height) {
        for x in starts(width) {
            tiles.push([x, y, side.min(width), side.min(height)]);
        }
    }
    tiles
}

/// Removes repeats of one object: the most confident box of a class wins over any that overlaps it
/// by more than `max_overlap`, or lies inside it by more than `max_inside`.
fn merge(mut detections: Vec<Detection>, max_overlap: f32, max_inside: f32) -> Vec<Detection> {
    detections.sort_by(|a, b| b.score.total_cmp(&a.score));
    let area = |b: &[f32; 4]| (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let mut kept: Vec<Detection> = Vec::new();
    for d in detections {
        let repeat = kept.iter().any(|k| {
            if k.class_id != d.class_id {
                return false;
            }
            let [a, b] = [&k.bbox, &d.bbox];
            let both = area(&[a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]);
            let union = area(a) + area(b) - both;
            both > 0.0 && (both / union > max_overlap || both / area(a).min(area(b)) > max_inside)
        });
        if !repeat {
            kept.push(d);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_the_picture() {
        let tiles = tiles(1920, 1080, 3);
        assert!(tiles.iter().any(|t| t[0] + t[2] == 1920 && t[1] + t[3] == 1080));
        assert!(tiles.iter().all(|t| t[0] + t[2] <= 1920 && t[1] + t[3] <= 1080));
        assert_eq!(tiles.len(), 6);
    }

    #[test]
    fn repeats_are_merged_but_neighbours_are_not() {
        let at = |x: f32, score| Detection { class_id: 0, score, bbox: [x, 0.0, x + 10.0, 10.0], track_id: None };
        let kept = merge(vec![at(0.0, 0.5), at(1.0, 0.9), at(30.0, 0.6)], 0.55, 0.8);
        assert_eq!(kept.iter().map(|d| d.score).collect::<Vec<_>>(), [0.9, 0.6]);
    }
}
