//! Sending an alert to an address the user chose.

use std::io::Write;
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};

use crate::media;

/// The shortest time between two alerts, so that a flickering detection does not flood anyone.
pub const PAUSE: Duration = Duration::from_secs(30);

/// Says whether enough time has passed since the last alert.
#[derive(Default)]
pub struct Limit(Option<Instant>);

impl Limit {
    pub fn allow(&mut self) -> bool {
        let allowed = self.0.is_none_or(|last| last.elapsed() >= PAUSE);
        if allowed {
            self.0 = Some(Instant::now());
        }
        allowed
    }
}

/// `body` with the message under the names chat services read: `text` (Slack) and `content` (Discord).
pub fn message(text: &str, mut body: Value) -> Value {
    body["text"] = json!(text);
    body["content"] = json!(text);
    body
}

/// Posts `body` as JSON. Windows ships curl, which also knows the system's certificates and proxy.
pub fn webhook(url: &str, body: &Value) -> Result<()> {
    check(url)?;
    let mut child = media::command("curl")
        .args(["-q", "--silent", "--show-error", "--globoff", "--max-time", "10", "--proto", "=http,https"])
        .args(["--header", "Content-Type: application/json", "--data-binary", "@-"])
        .args(["--output", "NUL", "--write-out", "%{http_code}", "--url", url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("could not run curl")?;
    child.stdin.take().expect("stdin is piped").write_all(body.to_string().as_bytes())?;
    let output = child.wait_with_output()?;
    if !output.status.success() {
        bail!("webhook failed: {}", String::from_utf8_lossy(&output.stderr).trim());
    }
    let code = String::from_utf8_lossy(&output.stdout);
    ensure!(code.starts_with('2'), "webhook failed: the server answered {code}");
    Ok(())
}

pub fn check(url: &str) -> Result<()> {
    let lower = url.to_ascii_lowercase();
    ensure!(lower.starts_with("http://") || lower.starts_with("https://"), "a webhook address starts with http:// or https://");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn alerts_are_spaced_out_and_only_go_to_web_addresses() {
        let mut limit = super::Limit::default();
        assert!(limit.allow());
        assert!(!limit.allow());
        assert!(super::check("https://example.com/hook").is_ok());
        assert!(super::check("file:///c:/secret").is_err());
    }
}
