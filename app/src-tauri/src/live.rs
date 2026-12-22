//! Live sources: network streams (RTSP, HTTP, HLS) and webcams. Frames that arrive while the model
//! is busy are dropped, so what is shown stays current.

use std::io::Read;
use std::path::Path;
use std::process::{Child, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Context, Result};
use image::RgbImage;

use crate::media;

/// A network address, a file to play in real time, or `webcam:<device name>`.
fn input(source: &str) -> Result<Vec<String>> {
    let text = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    if let Some(name) = source.strip_prefix("webcam:") {
        ensure!(!name.is_empty(), "name the camera, as in webcam:Integrated Camera");
        return Ok(text(&["-f", "dshow", "-i", &format!("video={name}")]));
    }
    let lower = source.to_ascii_lowercase();
    if lower.starts_with("rtsp://") || lower.starts_with("rtsps://") {
        // TCP loses no packets; sources that only offer UDP are still tried that way.
        Ok(text(&["-rtsp_flags", "prefer_tcp", "-i", source]))
    } else if ["http://", "https://", "rtmp://", "udp://", "srt://"].iter().any(|p| lower.starts_with(p)) {
        // A stream from elsewhere must not be able to make ffmpeg read local files.
        let mut args = text(&["-protocol_whitelist", "http,https,tcp,tls,crypto,udp,rtp,rtmp,srt,hls", "-i", source]);
        // A recording served over HTTP would otherwise be read as fast as it downloads.
        if lower.starts_with("http") {
            args.insert(0, "-re".into());
        }
        Ok(args)
    } else if Path::new(source).is_file() {
        Ok(text(&["-re", "-format_whitelist", media::FORMATS, "-i", source]))
    } else {
        bail!("use an rtsp, http, https, rtmp, udp or srt address, webcam:<name>, or a video file")
    }
}

/// Removes user names and passwords from any address in `text`, so errors can be shown.
pub fn without_login(text: &str) -> String {
    let mut parts = text.split("://");
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        let host_end = part.find(|c: char| c == '/' || c.is_whitespace()).unwrap_or(part.len());
        let start = part[..host_end].rfind('@').map_or(0, |at| at + 1);
        out.push_str("://");
        out.push_str(&part[start..]);
    }
    out
}

/// The names of the cameras Windows offers.
pub fn cameras() -> Result<Vec<String>> {
    let output = media::command("ffmpeg")
        .args(["-hide_banner", "-nostdin", "-list_devices", "true", "-f", "dshow", "-i", "dummy"])
        .output()
        .context("could not run ffmpeg")?;
    Ok(String::from_utf8_lossy(&output.stderr)
        .lines()
        .filter(|l| l.ends_with("(video)"))
        .filter_map(|l| Some(l.split('"').nth(1)?.to_owned()))
        .collect())
}

/// Pictures are read at this size at most: enough to show, and quick to handle.
const MAX_SIDE: u32 = 1280;

pub struct Live {
    child: Child,
    frames: Receiver<()>,
    latest: Arc<Mutex<Option<RgbImage>>>,
    errors: Arc<Mutex<String>>,
    pub width: u32,
    pub height: u32,
}

impl Live {
    /// `record` also saves the stream to an .mkv or .ts file, which stay readable if cut off.
    pub fn open(source: &str, record: Option<&Path>) -> Result<Self> {
        let args = input(source)?;
        let probe = media::command("ffprobe")
            .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0"])
            // ffprobe takes the same input options, apart from playing in real time.
            .args(args.iter().filter(|a| *a != "-re").map(|a| if a == "-i" { "" } else { a }).filter(|a| !a.is_empty()))
            .stdin(Stdio::null())
            .output()
            .context("could not run ffprobe")?;
        let text = String::from_utf8_lossy(&probe.stdout);
        let mut size = text.trim().split(',').filter_map(|v| v.trim().parse::<u32>().ok());
        let (Some(w), Some(h)) = (size.next(), size.next()) else {
            bail!("could not open the stream: {}", without_login(String::from_utf8_lossy(&probe.stderr).trim()));
        };
        ensure!(w > 1 && h > 1, "the stream has no picture");
        let scale = (MAX_SIDE as f64 / w.max(h) as f64).min(1.0);
        let even = |v: u32| ((v as f64 * scale) as u32 & !1).max(2);
        let (width, height) = (even(w), even(h));

        let mut ffmpeg = media::command("ffmpeg");
        ffmpeg.args(["-v", "error", "-nostdin"]).args(&args);
        ffmpeg.args(["-map", "0:v:0", "-vf", &format!("scale={width}:{height}"), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]);
        if let Some(file) = record {
            let extension = file.extension().and_then(|e| e.to_str()).unwrap_or_default();
            ensure!(extension.eq_ignore_ascii_case("mkv") || extension.eq_ignore_ascii_case("ts"), "record to an .mkv or .ts file");
            ensure!(!file.exists(), "{} already exists", file.display());
            ffmpeg.args(["-map", "0:v:0", "-map", "0:a:0?", "-c:v", "h264_mf", "-pix_fmt", "yuv420p", "-c:a", "aac", "-n"]).arg(file);
        }
        let mut child = ffmpeg.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().context("could not run ffmpeg")?;
        let mut stdout = child.stdout.take().expect("stdout is piped");
        let mut stderr = child.stderr.take().expect("stderr is piped");
        let errors = Arc::new(Mutex::new(String::new()));
        let log = errors.clone();
        std::thread::spawn(move || {
            let mut chunk = [0; 1024];
            while let Ok(n @ 1..) = stderr.read(&mut chunk) {
                let mut log = log.lock().unwrap_or_else(|p| p.into_inner());
                if log.len() < 4000 {
                    log.push_str(&String::from_utf8_lossy(&chunk[..n]));
                }
            }
        });
        let latest = Arc::new(Mutex::new(None));
        let slot = latest.clone();
        let (ready, frames) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || loop {
            let mut buffer = vec![0; (width * height * 3) as usize];
            if stdout.read_exact(&mut buffer).is_err() {
                break;
            }
            *slot.lock().unwrap_or_else(|p| p.into_inner()) = RgbImage::from_raw(width, height, buffer);
            // Full means a frame is already waiting to be taken.
            let _ = ready.try_send(());
        });
        Ok(Live { child, frames, latest, errors, width, height })
    }

    /// Waits briefly for a newer frame. `Ok(None)` means none yet; an error means the stream ended.
    pub fn next_frame(&mut self) -> Result<Option<RgbImage>> {
        match self.frames.recv_timeout(Duration::from_millis(200)) {
            Ok(()) => Ok(self.latest.lock().unwrap_or_else(|p| p.into_inner()).take()),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => {
                let _ = self.child.wait();
                std::thread::sleep(Duration::from_millis(100));
                let log = self.errors.lock().map(|l| l.trim().to_owned()).unwrap_or_default();
                Err(anyhow!(if log.is_empty() { "the stream ended".to_owned() } else { without_login(&log) }))
            }
        }
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_known_kinds_of_source_are_accepted() {
        assert!(super::input("rtsp://camera/1").is_ok());
        assert!(super::input("webcam:Cam").is_ok());
        assert!(super::input("concat:a|b").is_err());
        assert!(super::input("file:secret").is_err());
    }

    #[test]
    fn logins_are_left_out_of_messages() {
        assert_eq!(super::without_login("rtsp://bob:p@ss@cam:554/a: failed"), "rtsp://cam:554/a: failed");
        assert_eq!(super::without_login("http://cam/a@b and no address"), "http://cam/a@b and no address");
    }
}
