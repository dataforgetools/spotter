//! Runs the real models. Needs `models/*.onnx`, ffmpeg, and a photo:
//!
//!     SPOTTER_TEST_IMAGE=path/to/photo.jpg cargo test --release --test e2e -- --ignored --nocapture

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use spotter_lib::engine::{Detection, Device, Engine, SIZE};
use spotter_lib::export::{self, Frame, Painter};
use spotter_lib::media::{self, Frames};
use spotter_lib::models;

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let area = |r: &[f32; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    w * h / (area(a) + area(b) - w * h)
}

fn confident(detections: &[Detection]) -> Vec<&Detection> {
    detections.iter().filter(|d| d.score >= 0.5).collect()
}

#[test]
#[ignore]
fn images_and_video() {
    let photo = PathBuf::from(std::env::var("SPOTTER_TEST_IMAGE").expect("set SPOTTER_TEST_IMAGE"));
    let models = models::list(&[Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")]);
    assert!(!models.is_empty(), "no models exported");

    let picture = media::load_image(&photo).unwrap();
    let (width, height) = picture.dimensions();
    let input = media::model_input(&picture, SIZE);

    for model in models.iter().filter(|m| !m.is_open()) {
        let mut runs = Vec::new();
        for device in [Device::Cpu, Device::Gpu] {
            let mut engine = Engine::load(model, device).unwrap();
            assert_eq!(engine.device, device, "{}: fell back to another device", model.id);
            engine.detect(&input, width, height).unwrap();
            let started = Instant::now();
            for _ in 0..3 {
                engine.detect(&input, width, height).unwrap();
            }
            let found = engine.detect(&input, width, height).unwrap();
            println!("{} {device:?}: {:.0} ms", model.id, started.elapsed().as_secs_f64() * 250.0);
            for d in confident(&found) {
                println!("    {} {:.2} {:?}", model.labels[d.class_id as usize], d.score, d.bbox);
            }
            assert!(!confident(&found).is_empty(), "{}: nothing detected", model.id);
            runs.push(found);
        }
        // Both devices must agree on every clear detection.
        for a in confident(&runs[0]) {
            assert!(
                runs[1].iter().any(|b| a.class_id == b.class_id && iou(&a.bbox, &b.bbox) > 0.9 && (a.score - b.score).abs() < 0.1),
                "{}: GPU and CPU disagree on {a:?}",
                model.id
            );
        }
    }

    // Typed phrases: the photo has to contain a person and a bus.
    for base in ["find", "find-accurate"] {
        let Some(model) = models::resolve(&models, &format!("{base}:elephant,bus,person")) else { continue };
        let mut engine = Engine::load(&model, Device::Gpu).unwrap();
        let side = model.input_side();
        let found = engine.detect(&media::model_input(&picture, side), width, height).unwrap();
        for d in confident(&found) {
            println!("{base}: {} {:.2} {:?}", model.labels[d.class_id as usize], d.score, d.bbox);
        }
        assert!(confident(&found).iter().any(|d| d.class_id == 1), "{base}: no bus");
        assert!(confident(&found).iter().all(|d| d.class_id != 0), "{base}: saw an elephant");
    }

    let dir = std::env::temp_dir().join("spotter-e2e");
    std::fs::create_dir_all(&dir).unwrap();
    let clip = dir.join("clip.mp4");
    let made = media::command("ffmpeg")
        .args(["-v", "error", "-y", "-loop", "1", "-i"])
        .arg(&photo)
        .args(["-f", "lavfi", "-i", "sine=frequency=440", "-t", "2", "-r", "30"])
        .args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "h264_mf", "-pix_fmt", "yuv420p", "-c:a", "aac"])
        .arg(&clip)
        .status()
        .unwrap();
    assert!(made.success());

    let info = media::probe(&clip).unwrap();
    assert!((info.duration - 2.0).abs() < 0.1 && (info.fps - 30.0).abs() < 0.1, "{info:?}");

    let mut engine = Engine::load(&models[0], Device::Gpu).unwrap();
    let mut decoder = Frames::open(&clip, 5.0, SIZE, SIZE).unwrap();
    let mut frames = Vec::new();
    while let Some(frame) = decoder.next_frame().unwrap() {
        let detections = engine.detect(&frame, info.width, info.height).unwrap();
        frames.push(Frame { time: frames.len() as f64 / 5.0, detections });
    }
    assert_eq!(frames.len(), 10);
    assert!(!confident(&frames[5].detections).is_empty());

    let painter = Painter::new(models[0].labels.clone(), export::Style { labels: true, legend: true, blur: false }).unwrap();
    let shown: Vec<Detection> = confident(&frames[0].detections).into_iter().cloned().collect();
    let annotated = dir.join("annotated.png");
    export::image(&photo, &annotated, &shown, &painter).unwrap();
    println!("annotated image: {}", annotated.display());

    let out = dir.join("annotated.mp4");
    let cancel = AtomicBool::new(false);
    assert!(export::video(&clip, &out, &frames, &painter, &cancel, |_| {}).unwrap());
    let exported = media::probe(&out).unwrap();
    assert!((exported.duration - 2.0).abs() < 0.1, "{exported:?}");
    println!("annotated video: {}", out.display());

    let stopped = dir.join("cancelled.mp4");
    let cancel = AtomicBool::new(true);
    assert!(!export::video(&clip, &stopped, &frames, &painter, &cancel, |_| {}).unwrap());
    assert!(!stopped.exists() && !stopped.with_extension("part.mp4").exists());

    // A missing file is an error, not an empty video.
    let mut missing = Frames::open(&dir.join("nope.mp4"), 5.0, SIZE, SIZE).unwrap();
    assert!(missing.next_frame().is_err());
}
