//! Making new things out of results: clips of the matching moments, sorted copies of files, and
//! training data.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{bail, ensure, Context, Result};
use serde_json::json;

use crate::media;
use crate::results::{Filter, Results};

/// `name.ext` in `folder`, or `name (2).ext` and so on if that is taken.
pub fn free_path(folder: &Path, stem: &str, extension: &str) -> PathBuf {
    let dot = if extension.is_empty() { "" } else { "." };
    let mut path = folder.join(format!("{stem}{dot}{extension}"));
    let mut n = 2;
    while path.exists() {
        path = folder.join(format!("{stem} ({n}){dot}{extension}"));
        n += 1;
    }
    path
}

fn parts(path: &Path) -> (String, String) {
    let text = |s: Option<&std::ffi::OsStr>| s.map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    (text(path.file_stem()), text(path.extension()))
}

/// Copies or moves a file into `folder` without replacing anything. Returns where it went.
pub fn transfer(file: &Path, folder: &Path, remove: bool) -> Result<PathBuf> {
    let (stem, extension) = parts(file);
    let target = free_path(folder, &stem, &extension);
    // Renaming only works within one drive.
    if remove && std::fs::rename(file, &target).is_ok() {
        return Ok(target);
    }
    std::fs::copy(file, &target).with_context(|| format!("could not copy to {}", target.display()))?;
    if remove {
        std::fs::remove_file(file)?;
    }
    Ok(target)
}

/// Widens each range by `pad` seconds and joins any that then touch.
fn padded(ranges: &[[f64; 2]], pad: f64) -> Vec<[f64; 2]> {
    let mut joined: Vec<[f64; 2]> = Vec::new();
    for &[from, to] in ranges {
        let (from, to) = ((from - pad).max(0.0), to + pad);
        match joined.last_mut() {
            Some(last) if from <= last[1] => last[1] = to,
            _ => joined.push([from, to]),
        }
    }
    joined
}

/// Saves each stretch of the video that has at least `min_count` matching objects as its own file.
pub fn clips(source: &Path, results: &Results, filter: &Filter, min_count: usize, pad: f64, folder: &Path) -> Result<Vec<PathBuf>> {
    ensure!(!media::is_image(source), "clips are made from videos");
    let ranges = padded(&results.find(filter, min_count), pad.max(0.1));
    ensure!(!ranges.is_empty(), "nothing matches, so there are no clips to save");
    let (stem, _) = parts(source);
    let mut written = Vec::new();
    for [from, to] in ranges {
        let out = free_path(folder, &format!("{stem}_{}s", from.round() as u64), "mp4");
        let done = media::command("ffmpeg")
            .args(["-v", "error", "-nostdin", "-n", "-ss", &format!("{from:.3}"), "-t", &format!("{:.3}", to - from)])
            .args(["-format_whitelist", media::FORMATS, "-i"])
            .arg(source)
            .args(["-map", "0:v:0", "-map", "0:a:0?", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
            .args(["-c:v", "h264_mf", "-rate_control", "quality", "-quality", "75", "-pix_fmt", "yuv420p", "-c:a", "aac"])
            .arg(&out)
            .stdin(Stdio::null())
            .output()
            .context("could not run ffmpeg")?;
        if !done.status.success() {
            let _ = std::fs::remove_file(&out);
            bail!("ffmpeg failed: {}", String::from_utf8_lossy(&done.stderr).trim());
        }
        written.push(out);
    }
    Ok(written)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Coco,
    Yolo,
    Voc,
}

impl std::str::FromStr for Format {
    type Err = anyhow::Error;
    fn from_str(text: &str) -> Result<Self> {
        match text {
            "coco" => Ok(Format::Coco),
            "yolo" => Ok(Format::Yolo),
            "voc" => Ok(Format::Voc),
            _ => bail!("the format is coco, yolo or voc"),
        }
    }
}

fn xml(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Writes pictures and their boxes into a new or empty folder, ready for labelling tools or
/// training. Video contributes each analysed frame. Returns the number of pictures.
pub fn dataset(all: &[Results], format: Format, folder: &Path) -> Result<usize> {
    std::fs::create_dir_all(folder)?;
    ensure!(std::fs::read_dir(folder)?.next().is_none(), "choose an empty folder for the dataset");
    let images = folder.join(if format == Format::Voc { "JPEGImages" } else { "images" });
    let labels = folder.join(if format == Format::Voc { "Annotations" } else { "labels" });
    std::fs::create_dir(&images)?;
    if format != Format::Coco {
        std::fs::create_dir(&labels)?;
    }
    // One class list across every file, in name order.
    let mut names: Vec<&str> =
        all.iter().flat_map(|r| &r.frames).flat_map(|f| &f.detections).map(|d| d.label.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    let class = |label: &str| names.binary_search(&label).expect("collected above");

    let (mut coco_images, mut coco_boxes, mut count) = (Vec::new(), Vec::new(), 0usize);
    for results in all {
        let source = Path::new(&results.source);
        let (stem, _) = parts(source);
        for frame in &results.frames {
            let picture = if media::is_image(source) {
                media::load_image(source)?
            } else {
                media::frame_at(source, frame.time, results.width, results.height)?
            };
            count += 1;
            let name = format!("{stem}_{count:06}");
            let file = format!("{name}.jpg");
            picture.save(images.join(&file))?;
            let (width, height) = picture.dimensions();
            match format {
                Format::Coco => {
                    coco_images.push(json!({ "id": count, "file_name": file, "width": width, "height": height }));
                    for d in &frame.detections {
                        let [x1, y1, x2, y2] = d.bbox;
                        coco_boxes.push(json!({
                            "id": coco_boxes.len() + 1, "image_id": count, "category_id": class(&d.label) + 1,
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
                        }));
                    }
                }
                Format::Yolo => {
                    let (w, h) = (width as f32, height as f32);
                    let rows: String = frame
                        .detections
                        .iter()
                        .map(|d| {
                            let [x1, y1, x2, y2] = d.bbox;
                            let (cx, cy) = ((x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h);
                            format!("{} {cx:.6} {cy:.6} {:.6} {:.6}\n", class(&d.label), (x2 - x1) / w, (y2 - y1) / h)
                        })
                        .collect();
                    std::fs::write(labels.join(format!("{name}.txt")), rows)?;
                }
                Format::Voc => {
                    let objects: String = frame
                        .detections
                        .iter()
                        .map(|d| {
                            let [x1, y1, x2, y2] = d.bbox.map(|v| v.round() as i32);
                            format!(
                                "  <object><name>{}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>\n",
                                xml(&d.label)
                            )
                        })
                        .collect();
                    let document = format!(
                        "<annotation>\n  <filename>{}</filename>\n  <size><width>{width}</width><height>{height}</height><depth>3</depth></size>\n{objects}</annotation>\n",
                        xml(&file)
                    );
                    std::fs::write(labels.join(format!("{name}.xml")), document)?;
                }
            }
        }
    }
    match format {
        Format::Coco => {
            let categories: Vec<_> = names.iter().enumerate().map(|(i, n)| json!({ "id": i + 1, "name": n })).collect();
            let document = json!({ "images": coco_images, "annotations": coco_boxes, "categories": categories });
            std::fs::write(folder.join("annotations.json"), serde_json::to_string(&document)?)?;
        }
        Format::Yolo => std::fs::write(folder.join("classes.txt"), names.join("\n"))?,
        Format::Voc => {}
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    #[test]
    fn padded_ranges_join_when_they_touch() {
        assert_eq!(super::padded(&[[0.2, 1.0], [2.5, 3.0], [9.0, 9.0]], 1.0), [[0.0, 4.0], [8.0, 10.0]]);
    }
}
