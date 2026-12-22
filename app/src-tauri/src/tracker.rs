//! Following objects from frame to frame, in the manner of ByteTrack: boxes are matched by overlap
//! with where each track is expected to be, confident ones first. Weak boxes can continue a track
//! (someone half hidden) but never start one. An object gone for longer than `FORGET_AFTER` gets its
//! old id back if one of the same class, size and colouring reappears within `REMEMBER`. Colour is
//! a rough guide: similarly dressed people can be confused, and a change of light can lose a match.

use image::RgbImage;

use crate::engine::Detection;

/// A detection this confident may start a track.
const START_SCORE: f32 = 0.5;
const STRONG_OVERLAP: f32 = 0.2;
const WEAK_OVERLAP: f32 = 0.4;
/// Seconds a track survives without a match.
const FORGET_AFTER: f64 = 1.0;
/// Seconds a lost track can still be recognised by its colouring.
const REMEMBER: f64 = 30.0;
/// Shared fraction of the two colour histograms needed to call them the same object.
const SAME_LOOK: f32 = 0.75;
/// Frames a track must be seen in to count as an object; fewer is usually a false detection.
pub const MIN_FRAMES: usize = 3;

struct Track {
    id: u32,
    class_id: u32,
    bbox: [f32; 4],
    /// Centre movement in pixels per second.
    velocity: (f32, f32),
    seen: f64,
    matched_once: bool,
    look: Option<Look>,
}

/// Colour histograms of the upper and lower half of a box.
type Look = Vec<f32>;

/// The video frame, and the source size its boxes are measured in.
#[derive(Clone, Copy)]
pub struct Picture<'a> {
    pub image: &'a RgbImage,
    pub width: u32,
    pub height: u32,
}

fn look(picture: Picture, bbox: &[f32; 4]) -> Option<Look> {
    let (sx, sy) = (picture.image.width() as f32 / picture.width as f32, picture.image.height() as f32 / picture.height as f32);
    // The middle of the box, to leave out most of the background.
    let (w, h) = (bbox[2] - bbox[0], bbox[3] - bbox[1]);
    let x0 = ((bbox[0] + w * 0.2) * sx) as u32;
    let x1 = (((bbox[2] - w * 0.2) * sx) as u32).min(picture.image.width());
    let y0 = ((bbox[1] + h * 0.1) * sy) as u32;
    let y1 = (((bbox[3] - h * 0.1) * sy) as u32).min(picture.image.height());
    if x1 < x0 + 4 || y1 < y0 + 8 {
        return None;
    }
    let mut bins = vec![0f32; 128];
    for y in y0..y1 {
        let half = usize::from(y >= (y0 + y1) / 2);
        for x in x0..x1 {
            let p = picture.image.get_pixel(x, y);
            let colour = (p[0] as usize / 64) * 16 + (p[1] as usize / 64) * 4 + p[2] as usize / 64;
            bins[half * 64 + colour] += 1.0;
        }
    }
    let total: f32 = bins.iter().sum();
    bins.iter_mut().for_each(|b| *b /= total);
    Some(bins)
}

fn likeness(a: &Look, b: &Look) -> f32 {
    a.iter().zip(b).map(|(a, b)| a.min(*b)).sum()
}

impl Track {
    fn expected(&self, time: f64) -> [f32; 4] {
        let dt = (time - self.seen) as f32;
        let (dx, dy) = (self.velocity.0 * dt, self.velocity.1 * dt);
        let [x1, y1, x2, y2] = self.bbox;
        [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
    }
}

fn centre(b: &[f32; 4]) -> (f32, f32) {
    ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
}

fn overlap(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let width = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let height = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let area = |r: &[f32; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let union = area(a) + area(b) - width * height;
    if union > 0.0 {
        width * height / union
    } else {
        0.0
    }
}

#[derive(Default)]
pub struct Tracker {
    tracks: Vec<Track>,
    last_id: u32,
}

impl Tracker {
    /// Sets `track_id` on the detections of the frame at `time`. Frames must be given in order.
    pub fn update(&mut self, time: f64, detections: &mut [Detection], picture: Option<Picture>) {
        self.tracks.retain(|t| time - t.seen <= REMEMBER);
        let mut taken = vec![false; self.tracks.len()];
        for d in detections.iter_mut() {
            d.track_id = None;
        }

        for (strong, needed) in [(true, STRONG_OVERLAP), (false, WEAK_OVERLAP)] {
            let mut pairs = Vec::new();
            for (d, det) in detections.iter().enumerate() {
                if (det.score >= START_SCORE) != strong {
                    continue;
                }
                for (t, track) in self.tracks.iter().enumerate() {
                    let amount = overlap(&det.bbox, &track.expected(time));
                    if !taken[t] && time - track.seen <= FORGET_AFTER && track.class_id == det.class_id && amount >= needed {
                        pairs.push((amount, d, t));
                    }
                }
            }
            // Best overlaps claim their tracks first.
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, d, t) in pairs {
                if taken[t] || detections[d].track_id.is_some() {
                    continue;
                }
                taken[t] = true;
                let track = &mut self.tracks[t];
                let dt = (time - track.seen) as f32;
                if dt > 0.0 {
                    let (from, to) = (centre(&track.bbox), centre(&detections[d].bbox));
                    let latest = ((to.0 - from.0) / dt, (to.1 - from.1) / dt);
                    track.velocity = if track.matched_once {
                        ((track.velocity.0 + latest.0) / 2.0, (track.velocity.1 + latest.1) / 2.0)
                    } else {
                        latest
                    };
                    track.matched_once = true;
                }
                track.bbox = detections[d].bbox;
                track.seen = time;
                // Weak boxes are often half hidden, so they do not change how the object looks.
                if strong {
                    if let Some(now) = picture.and_then(|p| look(p, &track.bbox)) {
                        match &mut track.look {
                            Some(old) => old.iter_mut().zip(now).for_each(|(o, n)| *o = *o * 0.8 + n * 0.2),
                            None => track.look = Some(now),
                        }
                    }
                }
                detections[d].track_id = Some(track.id);
            }
        }

        for det in detections.iter_mut().filter(|d| d.track_id.is_none() && d.score >= START_SCORE) {
            let appearance = picture.and_then(|p| look(p, &det.bbox));
            // A lost object that looks the same takes its old id back.
            let height = |b: &[f32; 4]| b[3] - b[1];
            let returning = appearance.as_ref().and_then(|now| {
                self.tracks
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| time - t.seen > FORGET_AFTER && t.class_id == det.class_id)
                    .filter(|(_, t)| (0.6..1.6).contains(&(height(&det.bbox) / height(&t.bbox))))
                    .filter_map(|(i, t)| Some((i, likeness(now, t.look.as_ref()?))))
                    .filter(|(_, same)| *same >= SAME_LOOK)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
            });
            if let Some((i, _)) = returning {
                let track = &mut self.tracks[i];
                (track.bbox, track.seen, track.velocity, track.matched_once) = (det.bbox, time, (0.0, 0.0), false);
                det.track_id = Some(track.id);
                continue;
            }
            self.last_id += 1;
            det.track_id = Some(self.last_id);
            self.tracks.push(Track {
                id: self.last_id,
                class_id: det.class_id,
                bbox: det.bbox,
                velocity: (0.0, 0.0),
                seen: time,
                matched_once: false,
                look: appearance,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f32, score: f32) -> Detection {
        Detection { class_id: 0, score, bbox: [x, 0.0, x + 20.0, 50.0], track_id: None }
    }

    fn ids(tracker: &mut Tracker, time: f64, mut detections: Vec<Detection>) -> Vec<Option<u32>> {
        tracker.update(time, &mut detections, None);
        detections.iter().map(|d| d.track_id).collect()
    }

    #[test]
    fn objects_passing_each_other_keep_their_ids() {
        let mut tracker = Tracker::default();
        for step in 0..11 {
            let x = step as f32 * 10.0;
            // One walks right, one left; they cross half way.
            let found = ids(&mut tracker, step as f64 * 0.2, vec![at(x, 0.9), at(100.0 - x, 0.9)]);
            assert_eq!(found, [Some(1), Some(2)], "step {step}");
        }
    }

    #[test]
    fn weak_boxes_continue_a_track_but_never_start_one() {
        let mut tracker = Tracker::default();
        assert_eq!(ids(&mut tracker, 0.0, vec![at(0.0, 0.9), at(200.0, 0.3)]), [Some(1), None]);
        assert_eq!(ids(&mut tracker, 0.2, vec![at(2.0, 0.3)]), [Some(1)]);
    }

    #[test]
    fn a_returning_object_is_recognised_by_its_colour() {
        let image = RgbImage::from_fn(300, 50, |x, _| image::Rgb(if x < 150 { [200, 0, 0] } else { [0, 0, 200] }));
        let picture = Some(Picture { image: &image, width: 300, height: 50 });
        let mut tracker = Tracker::default();
        let mut seen = |time: f64, x: f32| {
            let mut found = [at(x, 0.9)];
            tracker.update(time, &mut found, picture);
            found[0].track_id
        };
        assert_eq!(seen(0.0, 10.0), Some(1));
        // Back five seconds later, elsewhere: red again is the same one, blue is someone new.
        assert_eq!(seen(5.0, 100.0), Some(1));
        assert_eq!(seen(10.0, 200.0), Some(2));
    }

    #[test]
    fn a_short_gap_is_bridged_and_a_long_one_is_not() {
        let mut tracker = Tracker::default();
        assert_eq!(ids(&mut tracker, 0.0, vec![at(0.0, 0.9)]), [Some(1)]);
        assert_eq!(ids(&mut tracker, 0.8, vec![at(3.0, 0.9)]), [Some(1)]);
        assert_eq!(ids(&mut tracker, 2.5, vec![at(3.0, 0.9)]), [Some(2)]);
    }
}
