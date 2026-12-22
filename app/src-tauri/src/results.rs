//! The results document shared by the command line and MCP server.
//! It has the same fields as the window's "export JSON".

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::AtomicBool;

use anyhow::{bail, ensure, Context, Result};

use serde::{Deserialize, Serialize};

use crate::engine::{Detection, Device};
use crate::export::{self, Painter, Style};
use crate::media;
use crate::tracker::MIN_FRAMES;

pub const BOX_FORMAT: &str = "x1,y1,x2,y2 pixels";

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Object {
    pub label: String,
    pub class_id: u32,
    pub score: f32,
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_id: Option<u32>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Frame {
    pub time: f64,
    pub detections: Vec<Object>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Results {
    pub source: String,
    pub width: u32,
    pub height: u32,
    pub model: String,
    pub device: Device,
    /// Analysed frames per second of video; 0 for images and "every frame".
    #[serde(rename = "sampleFps", default)]
    pub sample_fps: f64,
    /// The job was cancelled before the end.
    #[serde(default)]
    pub partial: bool,
    /// Set when only part of a video was analysed, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<f64>,
    #[serde(default)]
    pub threshold: f64,
    #[serde(default)]
    pub box_format: String,
    pub frames: Vec<Frame>,
}

/// Which detections to keep.
#[derive(Clone, Debug, Default)]
pub struct Filter {
    pub min_score: f32,
    /// Lower-case class names; empty keeps everything.
    pub classes: Vec<String>,
}

impl Filter {
    pub fn keeps(&self, object: &Object) -> bool {
        object.score >= self.min_score
            && (self.classes.is_empty() || self.classes.iter().any(|c| c.eq_ignore_ascii_case(&object.label)))
    }

    pub fn apply(&self, objects: &[Object]) -> Vec<Object> {
        objects.iter().filter(|o| self.keeps(o)).cloned().collect()
    }
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct ClassSummary {
    pub label: String,
    /// The most seen in any one frame.
    pub max_in_frame: usize,
    /// Distinct tracked objects over the whole video: an estimate. Absent for images.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unique: Option<usize>,
    pub frames: usize,
    /// `[first, last]` times in seconds of each unbroken run of analysed frames.
    pub ranges: Vec<[f64; 2]>,
}

impl Results {
    pub fn filtered(&self, filter: &Filter) -> Results {
        let frames = self.frames.iter().map(|f| Frame { time: f.time, detections: filter.apply(&f.detections) }).collect();
        Results { frames, threshold: self.threshold.max(filter.min_score as f64), ..self.clone() }
    }

    /// Time ranges in which at least `min_count` detections pass the filter.
    pub fn find(&self, filter: &Filter, min_count: usize) -> Vec<[f64; 2]> {
        let mut ranges: Vec<[f64; 2]> = Vec::new();
        let mut previous = false;
        for frame in &self.frames {
            let found = frame.detections.iter().filter(|o| filter.keeps(o)).count() >= min_count;
            if found {
                match ranges.last_mut() {
                    Some(range) if previous => range[1] = frame.time,
                    _ => ranges.push([frame.time, frame.time]),
                }
            }
            previous = found;
        }
        ranges
    }

    /// Per-class counts and time ranges, most numerous first.
    pub fn summary(&self, filter: &Filter) -> Vec<ClassSummary> {
        // label -> (summary, index of the last frame it was in)
        let mut classes: BTreeMap<&str, (ClassSummary, usize)> = BTreeMap::new();
        // (label, track) -> frames it was seen in
        let mut tracks: HashMap<(&str, u32), usize> = HashMap::new();
        for (index, frame) in self.frames.iter().enumerate() {
            let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
            for object in frame.detections.iter().filter(|o| filter.keeps(o)) {
                *counts.entry(&object.label).or_default() += 1;
                if let Some(id) = object.track_id {
                    *tracks.entry((&object.label, id)).or_default() += 1;
                }
            }
            for (label, count) in counts {
                let (summary, last) = classes.entry(label).or_insert_with(|| {
                    let summary = ClassSummary { label: label.into(), max_in_frame: 0, unique: None, frames: 0, ranges: Vec::new() };
                    (summary, usize::MAX)
                });
                summary.max_in_frame = summary.max_in_frame.max(count);
                summary.frames += 1;
                match summary.ranges.last_mut() {
                    Some(range) if last.wrapping_add(1) == index => range[1] = frame.time,
                    _ => summary.ranges.push([frame.time, frame.time]),
                }
                *last = index;
            }
        }
        let mut list: Vec<ClassSummary> = classes.into_values().map(|(s, _)| s).collect();
        if self.frames.iter().any(|f| f.detections.iter().any(|d| d.track_id.is_some())) {
            // A very short clip cannot show anything three times.
            let needed = MIN_FRAMES.min(self.frames.len());
            for class in &mut list {
                let seen = tracks.iter().filter(|((label, _), &frames)| *label == class.label && frames >= needed);
                class.unique = Some(seen.count());
            }
        }
        list.sort_by_key(|s| std::cmp::Reverse((s.max_in_frame, s.frames)));
        list
    }

    pub fn csv(&self) -> String {
        let tracked = self.frames.iter().any(|f| f.detections.iter().any(|d| d.track_id.is_some()));
        let header = "time_s,label,score,x1,y1,x2,y2";
        let mut rows = vec![if tracked { format!("{header},track_id") } else { header.to_owned() }];
        for frame in &self.frames {
            for d in &frame.detections {
                let [x1, y1, x2, y2] = d.bbox;
                let label = if d.label.contains([',', '"', '\n']) {
                    format!("\"{}\"", d.label.replace('"', "\"\""))
                } else {
                    d.label.clone()
                };
                let mut row = format!("{:.3},{label},{:.4},{x1:.1},{y1:.1},{x2:.1},{y2:.1}", frame.time, d.score);
                if tracked {
                    row.push(',');
                    row.extend(d.track_id.map(|id| id.to_string()));
                }
                rows.push(row);
            }
        }
        rows.join("\r\n")
    }

    /// Class names indexed by class id, taken from the detections themselves.
    pub fn class_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for d in self.frames.iter().flat_map(|f| &f.detections) {
            let id = d.class_id as usize;
            // A model has at most a few thousand classes; ignore nonsense from an edited file.
            if id < 100_000 {
                if id >= names.len() {
                    names.resize_with(id + 1, String::new);
                }
                names[id] = d.label.clone();
            }
        }
        names
    }

    /// Writes the file type named by `out`'s extension: `.json` or `.csv` data, or the source
    /// picture or video with boxes drawn. Returns `false` if cancelled.
    pub fn export(
        &self,
        source: &Path,
        out: &Path,
        style: Style,
        overwrite: bool,
        cancel: &AtomicBool,
        progress: impl FnMut(f64),
    ) -> Result<bool> {
        ensure!(overwrite || !out.exists(), "{} already exists", out.display());
        ensure!(!media::same_file(source, out), "choose a different file name from the original");
        let extension = out.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
        match extension.as_str() {
            "json" => std::fs::write(out, serde_json::to_string_pretty(self)?)
                .with_context(|| format!("could not write {}", out.display()))?,
            "csv" => std::fs::write(out, self.csv()).with_context(|| format!("could not write {}", out.display()))?,
            "png" | "jpg" | "jpeg" if media::is_image(source) => {
                let frame = self.export_frames().into_iter().next().map(|f| f.detections).unwrap_or_default();
                export::image(source, out, &frame, &Painter::new(self.class_names(), style)?)?;
            }
            "mp4" if !media::is_image(source) => {
                let painter = Painter::new(self.class_names(), style)?;
                return export::video(source, out, &self.export_frames(), &painter, cancel, progress);
            }
            _ => bail!("write .json or .csv, or .png / .jpg for an image, or .mp4 for a video"),
        }
        Ok(true)
    }

    pub fn export_frames(&self) -> Vec<export::Frame> {
        self.frames
            .iter()
            .map(|f| export::Frame {
                time: f.time,
                detections: f
                    .detections
                    .iter()
                    .map(|d| Detection { class_id: d.class_id, score: d.score, bbox: d.bbox, track_id: d.track_id })
                    .collect(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(label: &str, score: f32) -> Object {
        Object { label: label.into(), class_id: 0, score, bbox: [1.0, 2.0, 3.0, 4.0], track_id: None }
    }

    fn results(frames: Vec<Vec<Object>>) -> Results {
        Results {
            source: "a.mp4".into(),
            width: 10,
            height: 10,
            model: "m".into(),
            device: Device::Cpu,
            sample_fps: 1.0,
            partial: false,
            start: None,
            end: None,
            threshold: 0.0,
            box_format: BOX_FORMAT.into(),
            frames: frames.into_iter().enumerate().map(|(i, d)| Frame { time: i as f64, detections: d }).collect(),
        }
    }

    #[test]
    fn summary_splits_ranges_and_respects_the_filter() {
        let r = results(vec![
            vec![object("person", 0.9), object("person", 0.9)],
            vec![object("person", 0.9), object("car", 0.2)],
            vec![],
            vec![object("person", 0.9)],
        ]);
        let summary = r.summary(&Filter { min_score: 0.5, classes: vec![] });
        assert_eq!(
            summary,
            [ClassSummary { label: "person".into(), max_in_frame: 2, unique: None, frames: 3, ranges: vec![[0.0, 1.0], [3.0, 3.0]] }]
        );
    }

    #[test]
    fn unique_counts_ignore_tracks_seen_only_briefly() {
        let tracked = |id| Object { track_id: Some(id), ..object("person", 0.9) };
        let r = results(vec![vec![tracked(1)], vec![tracked(1), tracked(2)], vec![tracked(1)], vec![tracked(3)]]);
        assert_eq!(r.summary(&Filter::default())[0].unique, Some(1));
    }

    #[test]
    fn find_returns_runs_with_enough_objects() {
        let two = vec![object("person", 0.9), object("person", 0.9)];
        let r = results(vec![two.clone(), two.clone(), vec![object("person", 0.9)], two]);
        assert_eq!(r.find(&Filter::default(), 2), [[0.0, 1.0], [3.0, 3.0]]);
    }

    #[test]
    fn csv_matches_the_window_export() {
        let r = results(vec![vec![object("person", 0.5)]]);
        assert_eq!(r.csv(), "time_s,label,score,x1,y1,x2,y2\r\n0.000,person,0.5000,1.0,2.0,3.0,4.0");
    }

    #[test]
    fn reads_the_window_export() {
        let text = r#"{"source":"C:\\a.jpg","width":4,"height":4,"model":"rtdetrv2-s","device":"gpu","sampleFps":0,
            "partial":false,"threshold":0.5,"box_format":"x1,y1,x2,y2 pixels",
            "frames":[{"time":0,"detections":[{"label":"dog","class_id":16,"score":0.9,"box":[0,0,1,1]}]}]}"#;
        let r: Results = serde_json::from_str(text).unwrap();
        assert_eq!(r.class_names()[16], "dog");
    }
}
