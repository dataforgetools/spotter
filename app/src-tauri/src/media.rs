//! Reading images and video. Video goes through the `ffmpeg` / `ffprobe` command line tools.

use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::thread::JoinHandle;

use anyhow::{anyhow, bail, Context, Result};
use image::{imageops::FilterType, DynamicImage, ImageDecoder, ImageReader, RgbImage};
use serde::Serialize;

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Image,
    Video,
}

#[derive(Serialize, Clone, Debug)]
pub struct MediaInfo {
    pub kind: Kind,
    /// Display size: after EXIF / rotation metadata and pixel aspect ratio.
    pub width: u32,
    pub height: u32,
    pub duration: f64,
    pub fps: f64,
}

const IMAGE_EXT: &[&str] = &["jpg", "jpeg", "png", "bmp", "webp", "gif", "tif", "tiff"];

const VIDEO_EXT: &[&str] = &["mp4", "mov", "mkv", "avi", "webm", "m4v", "wmv", "mpg", "mpeg", "ts"];

/// Container formats ffmpeg may open. Leaves out playlists, which can pull in other files.
pub const FORMATS: &str = "mov,mp4,matroska,webm,avi,asf,mpeg,mpegts,mpegvideo,h264,hevc,flv,ogg,gif";

fn has_extension(path: &Path, list: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| list.contains(&e.to_ascii_lowercase().as_str()))
}

pub fn is_image(path: &Path) -> bool {
    has_extension(path, IMAGE_EXT)
}

pub fn is_video(path: &Path) -> bool {
    has_extension(path, VIDEO_EXT)
}

/// The images and videos directly inside a folder, in name order.
pub fn list_folder(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && (is_image(p) || is_video(p)))
        .collect();
    files.sort();
    Ok(files)
}

/// Decodes an image the right way up.
pub fn load_image(path: &Path) -> Result<RgbImage> {
    let mut decoder = ImageReader::open(path)?.with_guessed_format()?.into_decoder()?;
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(image.into_rgb8())
}

pub fn model_input(image: &RgbImage, side: u32) -> RgbImage {
    image::imageops::resize(image, side, side, FilterType::Triangle)
}

/// The copy shipped in `bin/` beside the executable (the source tree in development),
/// otherwise whatever is on `PATH`.
fn locate(program: &str) -> PathBuf {
    let file = format!("{program}{}", std::env::consts::EXE_SUFFIX);
    let beside = std::env::current_exe().ok().and_then(|p| Some(p.parent()?.join("bin")));
    let source = cfg!(debug_assertions).then(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("bin"));
    beside
        .into_iter()
        .chain(source)
        .map(|dir| dir.join(&file))
        .find(|path| path.exists())
        .unwrap_or_else(|| program.into())
}

pub fn command(program: &str) -> Command {
    let mut command = Command::new(locate(program));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    command
}

pub fn has_ffmpeg() -> bool {
    ["ffmpeg", "ffprobe"].iter().all(|program| {
        command(program)
            .arg("-version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

pub fn probe(path: &Path) -> Result<MediaInfo> {
    if is_image(path) {
        let (width, height) = load_image(path)?.dimensions();
        return Ok(MediaInfo { kind: Kind::Image, width, height, duration: 0.0, fps: 0.0 });
    }
    let output = command("ffprobe")
        .args(["-v", "error", "-format_whitelist", FORMATS])
        .args(["-select_streams", "v:0", "-show_streams", "-show_format", "-of", "json"])
        .arg(path)
        .output()
        .context("could not run ffprobe")?;
    if !output.status.success() {
        bail!("{}", String::from_utf8_lossy(&output.stderr).trim());
    }
    parse_probe(&serde_json::from_slice(&output.stdout)?)
}

fn ratio(text: &str) -> Option<f64> {
    let (num, den) = text.split_once(['/', ':'])?;
    let value = num.parse::<f64>().ok()? / den.parse::<f64>().ok()?;
    (value.is_finite() && value > 0.0).then_some(value)
}

fn parse_probe(json: &serde_json::Value) -> Result<MediaInfo> {
    let stream = json["streams"].get(0).ok_or_else(|| anyhow!("no video stream found"))?;
    let dimension = |key: &str| stream[key].as_u64().filter(|&v| v > 0).map(|v| v as u32);
    let (Some(mut width), Some(mut height)) = (dimension("width"), dimension("height")) else {
        bail!("video has no frame size");
    };
    if let Some(sar) = stream["sample_aspect_ratio"].as_str().and_then(ratio) {
        width = (width as f64 * sar).round() as u32;
    }
    let rotation = stream["side_data_list"]
        .as_array()
        .and_then(|list| list.iter().find_map(|d| d["rotation"].as_f64()))
        .unwrap_or(0.0);
    if (rotation.abs() - 90.0).abs() < 1.0 || (rotation.abs() - 270.0).abs() < 1.0 {
        std::mem::swap(&mut width, &mut height);
    }
    let fps = ["avg_frame_rate", "r_frame_rate"]
        .iter()
        .find_map(|key| stream[*key].as_str().and_then(ratio))
        .unwrap_or(25.0);
    let duration = [&stream["duration"], &json["format"]["duration"]]
        .iter()
        .find_map(|v| v.as_str()?.parse::<f64>().ok())
        .unwrap_or(0.0);
    Ok(MediaInfo { kind: Kind::Video, width, height, duration, fps })
}

/// Whether two paths name the same existing file.
pub fn same_file(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// The video frame showing at `time` seconds, at display size.
pub fn frame_at(path: &Path, time: f64, width: u32, height: u32) -> Result<RgbImage> {
    let output = command("ffmpeg")
        .args(["-v", "error", "-nostdin", "-ss", &format!("{:.3}", time.max(0.0))])
        .args(["-format_whitelist", FORMATS, "-i"])
        .arg(path)
        .args(["-map", "0:v:0", "-frames:v", "1", "-vf"])
        .arg(format!("scale={width}:{height}:flags=bilinear"))
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdin(Stdio::null())
        .output()
        .context("could not run ffmpeg")?;
    if !output.status.success() {
        bail!("ffmpeg failed: {}", String::from_utf8_lossy(&output.stderr).trim());
    }
    RgbImage::from_raw(width, height, output.stdout).ok_or_else(|| anyhow!("there is no frame at {time:.3} s"))
}

/// An ffmpeg process that writes raw RGB frames to stdout.
pub struct Frames {
    child: Child,
    stdout: ChildStdout,
    stderr: Option<JoinHandle<String>>,
    width: u32,
    height: u32,
}

impl Frames {
    /// Frames are resampled to a constant `fps`, so frame `i` is at `i / fps` seconds.
    pub fn open(path: &Path, fps: f64, width: u32, height: u32) -> Result<Self> {
        Self::open_part(path, fps, width, height, 0.0, None)
    }

    /// Like `open`, from `start` seconds up to `end`; frame `i` is then at `start + i / fps`.
    pub fn open_part(path: &Path, fps: f64, width: u32, height: u32, start: f64, end: Option<f64>) -> Result<Self> {
        let mut ffmpeg = command("ffmpeg");
        ffmpeg.args(["-v", "error", "-nostdin"]);
        if start > 0.0 {
            ffmpeg.args(["-ss", &format!("{start:.3}")]);
        }
        if let Some(end) = end {
            ffmpeg.args(["-t", &format!("{:.3}", end - start)]);
        }
        let mut child = ffmpeg
            .args(["-format_whitelist", FORMATS, "-i"])
            .arg(path)
            .args(["-map", "0:v:0", "-vf"])
            .arg(format!("fps={fps},scale={width}:{height}:flags=bilinear"))
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("could not run ffmpeg")?;
        let stdout = child.stdout.take().expect("stdout is piped");
        let mut pipe = child.stderr.take().expect("stderr is piped");
        // Drained on its own thread so a chatty decoder cannot stall the frame pipe.
        let stderr = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = pipe.read_to_string(&mut text);
            text
        });
        Ok(Frames { child, stdout, stderr: Some(stderr), width, height })
    }

    /// `None` at the end of the video.
    pub fn next_frame(&mut self) -> Result<Option<RgbImage>> {
        let mut buffer = vec![0; (self.width * self.height * 3) as usize];
        match self.stdout.read_exact(&mut buffer) {
            Ok(()) => Ok(RgbImage::from_raw(self.width, self.height, buffer)),
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                let status = self.child.wait()?;
                if !status.success() {
                    let log = self.stderr.take().and_then(|t| t.join().ok()).unwrap_or_default();
                    bail!("ffmpeg failed: {}", log.trim());
                }
                Ok(None)
            }
            Err(e) => Err(e.into()),
        }
    }
}

impl Drop for Frames {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_applies_rotation_and_pixel_aspect() {
        let json = serde_json::json!({
            "streams": [{
                "width": 1440, "height": 1080, "sample_aspect_ratio": "4:3",
                "avg_frame_rate": "30000/1001", "side_data_list": [{"rotation": -90}]
            }],
            "format": {"duration": "2.5"}
        });
        let info = parse_probe(&json).unwrap();
        assert_eq!((info.width, info.height), (1080, 1920));
        assert!((info.fps - 29.97).abs() < 0.01);
        assert_eq!(info.duration, 2.5);
    }
}
