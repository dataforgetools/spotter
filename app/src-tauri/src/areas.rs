//! Zones and counting lines, worked out from saved results without running the model again.
//! An object is where its feet are: the middle of the bottom edge of its box.

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;

use crate::results::{Filter, Object, Results};
use crate::tracker::MIN_FRAMES;

pub type Point = [f32; 2];

#[derive(Serialize, Debug, PartialEq)]
pub struct ZoneStats {
    /// The most inside at once.
    pub max_at_once: usize,
    /// Different tracked objects that were inside; an estimate. 0 for images.
    pub visitors: usize,
    /// Mean seconds each visitor spent inside.
    pub average_stay: f64,
    /// `[first, last]` times at which anything was inside.
    pub ranges: Vec<[f64; 2]>,
}

#[derive(Serialize, Debug, PartialEq, Default)]
pub struct LineStats {
    /// Crossings from the left of the line to the right, looking from its first point to its
    /// second on screen, by class.
    pub forward: BTreeMap<String, usize>,
    pub backward: BTreeMap<String, usize>,
}

fn feet(object: &Object) -> Point {
    let [x1, _, x2, y2] = object.bbox;
    [(x1 + x2) / 2.0, y2]
}

/// Ray casting.
fn inside(point: Point, polygon: &[Point]) -> bool {
    let mut within = false;
    let mut previous = match polygon.last() {
        Some(&p) => p,
        None => return false,
    };
    for &corner in polygon {
        let ([x1, y1], [x2, y2]) = (previous, corner);
        if (y1 > point[1]) != (y2 > point[1]) && point[0] < (x2 - x1) * (point[1] - y1) / (y2 - y1) + x1 {
            within = !within;
        }
        previous = corner;
    }
    within
}

/// Which side of the line through `a` and `b` a point is on; positive is the right on screen.
fn side(a: Point, b: Point, p: Point) -> f32 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

pub fn zone(results: &Results, polygon: &[Point], filter: &Filter) -> ZoneStats {
    let mut stays: HashMap<u32, (usize, f64)> = HashMap::new();
    let mut max_at_once = 0;
    let mut ranges: Vec<[f64; 2]> = Vec::new();
    let mut previous = false;
    for (index, frame) in results.frames.iter().enumerate() {
        // How long this frame stands for.
        let length = results.frames.get(index + 1).map_or(0.0, |next| next.time - frame.time);
        let found: Vec<&Object> = frame.detections.iter().filter(|o| filter.keeps(o) && inside(feet(o), polygon)).collect();
        max_at_once = max_at_once.max(found.len());
        for id in found.iter().filter_map(|o| o.track_id) {
            let stay = stays.entry(id).or_default();
            stay.0 += 1;
            stay.1 += length;
        }
        if !found.is_empty() {
            match ranges.last_mut() {
                Some(range) if previous => range[1] = frame.time,
                _ => ranges.push([frame.time, frame.time]),
            }
        }
        previous = !found.is_empty();
    }
    let needed = MIN_FRAMES.min(results.frames.len());
    let real: Vec<f64> = stays.values().filter(|s| s.0 >= needed).map(|s| s.1).collect();
    let average_stay = if real.is_empty() { 0.0 } else { real.iter().sum::<f64>() / real.len() as f64 };
    ZoneStats { max_at_once, visitors: real.len(), average_stay, ranges }
}

pub fn line(results: &Results, a: Point, b: Point, filter: &Filter) -> LineStats {
    let mut last: HashMap<u32, Point> = HashMap::new();
    let mut stats = LineStats::default();
    for frame in &results.frames {
        for object in frame.detections.iter().filter(|o| filter.keeps(o)) {
            let Some(id) = object.track_id else { continue };
            let now = feet(object);
            let Some(before) = last.insert(id, now) else { continue };
            let (from, to) = (side(a, b, before), side(a, b, now));
            // Crossed only if the path also passes between the line's two ends.
            if (from > 0.0) == (to > 0.0) || (side(before, now, a) > 0.0) == (side(before, now, b) > 0.0) {
                continue;
            }
            let count = if to > 0.0 { &mut stats.forward } else { &mut stats.backward };
            *count.entry(object.label.clone()).or_default() += 1;
        }
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Device;
    use crate::results::Frame;

    fn walk(xs: &[f32]) -> Results {
        let frames = xs
            .iter()
            .enumerate()
            .map(|(i, &x)| Frame {
                time: i as f64,
                detections: vec![Object { label: "person".into(), class_id: 0, score: 0.9, bbox: [x - 1.0, 0.0, x + 1.0, 50.0], track_id: Some(1) }],
            })
            .collect();
        Results {
            source: "a.mp4".into(),
            width: 100,
            height: 100,
            model: "m".into(),
            device: Device::Cpu,
            sample_fps: 1.0,
            partial: false,
            start: None,
            end: None,
            threshold: 0.0,
            box_format: String::new(),
            frames,
        }
    }

    #[test]
    fn counts_crossings_by_direction_only_between_the_ends() {
        let walked = walk(&[10.0, 40.0, 60.0, 40.0]);
        // A line drawn from the bottom up has larger x on its right.
        let stats = line(&walked, [50.0, 100.0], [50.0, 0.0], &Filter::default());
        assert_eq!((stats.forward["person"], stats.backward["person"]), (1, 1));
        let short = line(&walked, [50.0, 100.0], [50.0, 80.0], &Filter::default());
        assert_eq!(short, LineStats::default());
    }

    #[test]
    fn zone_measures_visitors_and_stay() {
        let square = [[30.0, 0.0], [70.0, 0.0], [70.0, 99.0], [30.0, 99.0]];
        let stats = zone(&walk(&[10.0, 40.0, 50.0, 60.0, 90.0]), &square, &Filter::default());
        assert_eq!(stats, ZoneStats { max_at_once: 1, visitors: 1, average_stay: 3.0, ranges: vec![[1.0, 3.0]] });
    }
}
