//! Burning detections into images and video.

use std::io::Write;
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};

use ab_glyph::{FontVec, PxScale};
use anyhow::{anyhow, bail, ensure, Context, Result};
use image::{Rgb, RgbImage};
use imageproc::drawing::{draw_filled_rect_mut, draw_hollow_rect_mut, draw_text_mut, text_size};
use imageproc::rect::Rect;
use serde::Deserialize;

use crate::engine::Detection;
use crate::media::{self, Frames};

#[derive(Deserialize, Clone, Debug)]
pub struct Frame {
    pub time: f64,
    pub detections: Vec<Detection>,
}

/// Matches the UI's `hsl(classId * 137.5, 85%, 60%)`.
fn color(class_id: u32) -> Rgb<u8> {
    let hue = (class_id as f32 * 137.5) % 360.0;
    let (s, l) = (0.85f32, 0.60f32);
    let a = s * l.min(1.0 - l);
    let channel = |n: f32| {
        let k = (n + hue / 30.0) % 12.0;
        ((l - a * (k - 3.0).min(9.0 - k).clamp(-1.0, 1.0)) * 255.0).round() as u8
    };
    Rgb([channel(0.0), channel(8.0), channel(4.0)])
}

/// What to put on exported pictures.
#[derive(Clone, Copy, Debug, Default)]
pub struct Style {
    /// Class names on the boxes.
    pub labels: bool,
    /// A corner panel with how many of each class are in the picture.
    pub legend: bool,
    /// Pixelate what was detected instead of drawing boxes round it.
    pub blur: bool,
}

pub struct Painter {
    font: Option<FontVec>,
    names: Vec<String>,
    style: Style,
}

impl Painter {
    pub fn new(names: Vec<String>, style: Style) -> Result<Self> {
        let font = if style.labels && !style.blur || style.legend {
            let windows = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".into());
            let bytes = ["segoeui.ttf", "arial.ttf"]
                .iter()
                .find_map(|f| std::fs::read(Path::new(&windows).join("Fonts").join(f)).ok())
                .ok_or_else(|| anyhow!("no system font found for labels"))?;
            Some(FontVec::try_from_vec(bytes)?)
        } else {
            None
        };
        Ok(Painter { font, names, style })
    }

    pub fn draw(&self, image: &mut RgbImage, detections: &[Detection]) {
        let longest = image.width().max(image.height()) as f32;
        let thickness = (longest / 500.0).round().max(2.0) as i32;
        let scale = PxScale::from((longest / 60.0).max(14.0));
        let outlined = if self.style.blur {
            detections.iter().for_each(|d| pixelate(image, d.bbox));
            &[]
        } else {
            detections
        };
        for d in outlined {
            let [x1, y1, x2, y2] = d.bbox.map(|v| v.round() as i32);
            let color = color(d.class_id);
            for i in 0..thickness {
                let (w, h) = (x2 - x1 - 2 * i, y2 - y1 - 2 * i);
                if w > 0 && h > 0 {
                    let rect = Rect::at(x1 + i, y1 + i).of_size(w as u32, h as u32);
                    draw_hollow_rect_mut(image, rect, color);
                }
            }
            let Some(font) = self.font.as_ref().filter(|_| self.style.labels) else { continue };
            let number = d.track_id.map(|id| format!(" #{id}")).unwrap_or_default();
            let text = format!(
                "{}{number} {:.0}%",
                self.name(d.class_id),
                d.score * 100.0
            );
            let (width, _) = text_size(scale, font, &text);
            let height = (scale.y * 1.25) as i32;
            let top = (y1 - height).max(0);
            let pad = thickness + 2;
            let back = Rect::at(x1, top).of_size(width + 2 * pad as u32, height as u32);
            draw_filled_rect_mut(image, back, color);
            draw_text_mut(image, Rgb([0, 0, 0]), x1 + pad, top, scale, font, &text);
        }
        if let Some(font) = self.font.as_ref().filter(|_| self.style.legend) {
            self.draw_legend(image, detections, font);
        }
    }

    fn name(&self, class_id: u32) -> String {
        self.names.get(class_id as usize).filter(|n| !n.is_empty()).cloned().unwrap_or_else(|| format!("class {class_id}"))
    }

    fn draw_legend(&self, image: &mut RgbImage, detections: &[Detection], font: &FontVec) {
        let mut counts = std::collections::BTreeMap::new();
        for d in detections {
            *counts.entry(d.class_id).or_insert(0usize) += 1;
        }
        if counts.is_empty() {
            return;
        }
        let mut rows: Vec<(u32, usize)> = counts.into_iter().collect();
        rows.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let scale = PxScale::from((image.width().max(image.height()) as f32 / 70.0).max(13.0));
        let line = (scale.y * 1.2) as i32;
        let texts: Vec<(u32, String)> = rows.iter().map(|&(id, n)| (id, format!("{} {n}", self.name(id)))).collect();
        let widest = texts.iter().map(|(_, t)| text_size(scale, font, t).0).max().unwrap_or(0) as i32;
        let (margin, swatch) = (line / 2, line / 2);
        let width = (widest + swatch + margin * 3) as u32;
        let height = (line * texts.len() as i32 + margin) as u32;
        // Darken what is behind, so the picture still shows through.
        for y in margin as u32..(margin as u32 + height).min(image.height()) {
            for x in margin as u32..(margin as u32 + width).min(image.width()) {
                image.get_pixel_mut(x, y).0.iter_mut().for_each(|c| *c /= 4);
            }
        }
        for (i, (id, text)) in texts.iter().enumerate() {
            let y = margin + margin / 2 + line * i as i32;
            draw_filled_rect_mut(image, Rect::at(margin * 2, y + (line - swatch) / 2).of_size(swatch as u32, swatch as u32), color(*id));
            draw_text_mut(image, Rgb([255, 255, 255]), margin * 2 + swatch + margin / 2, y, scale, font, text);
        }
    }
}

/// Replaces a box, and a little around it, with a few large blocks of its average colours.
fn pixelate(image: &mut RgbImage, [x1, y1, x2, y2]: [f32; 4]) {
    let (grow_x, grow_y) = ((x2 - x1) * 0.08, (y2 - y1) * 0.08);
    let left = (x1 - grow_x).max(0.0) as u32;
    let top = (y1 - grow_y).max(0.0) as u32;
    let right = ((x2 + grow_x).max(0.0) as u32).min(image.width());
    let bottom = ((y2 + grow_y).max(0.0) as u32).min(image.height());
    if right <= left || bottom <= top {
        return;
    }
    // About eight blocks across the longer side, whatever the size, so nothing stays recognisable.
    let block = ((right - left).max(bottom - top) / 8).max(8);
    for by in (top..bottom).step_by(block as usize) {
        for bx in (left..right).step_by(block as usize) {
            let (ex, ey) = ((bx + block).min(right), (by + block).min(bottom));
            let mut sum = [0u64; 3];
            for y in by..ey {
                for x in bx..ex {
                    let p = image.get_pixel(x, y);
                    (0..3).for_each(|c| sum[c] += p[c] as u64);
                }
            }
            let n = ((ex - bx) * (ey - by)) as u64;
            let average = Rgb(sum.map(|s| (s / n) as u8));
            (by..ey).for_each(|y| (bx..ex).for_each(|x| image.put_pixel(x, y, average)));
        }
    }
}

pub fn image(source: &Path, out: &Path, detections: &[Detection], painter: &Painter) -> Result<()> {
    ensure!(source != out, "choose a different file name from the original");
    let mut picture = media::load_image(source)?;
    painter.draw(&mut picture, detections);
    picture.save(out).with_context(|| format!("could not write {}", out.display()))
}

/// Re-encodes the video with boxes drawn on every frame, keeping the audio.
/// Boxes from each analysed frame are held until the next one.
/// Returns `false` if cancelled.
pub fn video(
    source: &Path,
    out: &Path,
    frames: &[Frame],
    painter: &Painter,
    cancel: &AtomicBool,
    mut progress: impl FnMut(f64),
) -> Result<bool> {
    ensure!(source != out, "choose a different file name from the original");
    let info = media::probe(source)?;
    // H.264 with 4:2:0 chroma needs even sides.
    let (width, height) = (info.width & !1, info.height & !1);
    let (sx, sy) = (width as f32 / info.width as f32, height as f32 / info.height as f32);
    let total = (info.duration * info.fps).max(1.0);
    let partial = out.with_extension("part.mp4");

    let mut decoder = Frames::open(source, info.fps, width, height)?;
    let mut encoder = media::command("ffmpeg")
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"])
        .args(["-s", &format!("{width}x{height}"), "-r", &info.fps.to_string(), "-i", "pipe:0"])
        .args(["-format_whitelist", media::FORMATS, "-i"])
        .arg(source)
        .args(["-map", "0:v:0", "-map", "1:a?"])
        .args(["-c:v", "h264_mf", "-rate_control", "quality", "-quality", "75", "-pix_fmt", "yuv420p"])
        .args(["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"])
        .arg(&partial)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("could not run ffmpeg")?;
    let mut pipe = encoder.stdin.take().expect("stdin is piped");

    // Privacy blur must not leave stretches uncovered.
    if painter.style.blur {
        let spacing = frames.windows(2).map(|w| w[1].time - w[0].time).next().unwrap_or(1.0);
        let complete = frames.first().is_some_and(|f| f.time < 1e-3) && frames.last().is_some_and(|f| f.time + spacing * 2.0 + 0.5 >= info.duration);
        ensure!(complete, "analyse the whole video before blurring it, or parts would stay visible");
    }
    // Boxes are only drawn over the part that was analysed.
    let spacing = frames.windows(2).map(|w| w[1].time - w[0].time).next().unwrap_or(1.0);
    let hold = (spacing * 1.5).max(0.5);
    let first = frames.first().map_or(0.0, |f| f.time);
    let last = frames.last().map_or(0.0, |f| f.time) + hold;

    let mut index = 0usize;
    let mut sample = 0usize;
    let mut cancelled = false;
    let written = loop {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break Ok(());
        }
        let mut picture = match decoder.next_frame() {
            Ok(Some(picture)) => picture,
            Ok(None) => break Ok(()),
            Err(e) => break Err(e),
        };
        let time = index as f64 / info.fps;
        while sample + 1 < frames.len() && frames[sample + 1].time <= time + 1e-3 {
            sample += 1;
        }
        if let Some(current) = frames.get(sample).filter(|_| time >= first - 1e-3 && time <= last) {
            // Blurring also covers where things will be at the next analysed frame.
            let next = frames.get(sample + 1).filter(|_| painter.style.blur);
            let scaled: Vec<Detection> = current
                .detections
                .iter()
                .chain(next.into_iter().flat_map(|f| &f.detections))
                .map(|d| {
                    let [x1, y1, x2, y2] = d.bbox;
                    Detection { bbox: [x1 * sx, y1 * sy, x2 * sx, y2 * sy], ..d.clone() }
                })
                .collect();
            painter.draw(&mut picture, &scaled);
        }
        // A write error means the encoder died; its message is collected below.
        if pipe.write_all(picture.as_raw()).is_err() {
            break Ok(());
        }
        index += 1;
        if index % 10 == 0 {
            progress((index as f64 / total).min(1.0));
        }
    };
    drop(pipe);
    let finished = encoder.wait_with_output()?;
    let result = written.and_then(|()| {
        if !cancelled && !finished.status.success() {
            bail!("ffmpeg failed: {}", String::from_utf8_lossy(&finished.stderr).trim());
        }
        Ok(())
    });
    if cancelled || result.is_err() {
        let _ = std::fs::remove_file(&partial);
        result?;
        return Ok(false);
    }
    std::fs::rename(&partial, out)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_match_css_hsl() {
        // hsl(0 85% 60%)
        assert_eq!(color(0), Rgb([240, 66, 66]));
    }
}
