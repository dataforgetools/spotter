//! Fine-tuning on the person's own labels. The work is done by `trainer/spotter_train.py` in a
//! Python environment that is downloaded the first time, because PyTorch is far too big to ship.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};

use crate::{media, models};

const PYTHON: &str = "3.11";
const PACKAGES: &[&str] = &[
    "PyYAML==6.0.2", "scipy==1.14.1", "onnx==1.16.2", "numpy==1.26.4", "pillow==11.0.0",
    "packaging==24.2", "faster-coco-eval==1.6.6", "pycocotools==2.0.8", "tensorboard==2.18.0",
];
const TORCH: [&str; 2] = ["torch==2.4.1", "torchvision==0.19.1"];

#[derive(Serialize, Clone, Copy, Debug)]
pub struct Tools {
    /// An NVIDIA card with a working driver. Other graphics cards train on the processor.
    pub gpu: bool,
    pub installed: bool,
    /// Rough size of the download when not installed.
    pub download_gb: f32,
}

fn home() -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA is not set")?;
    Ok(Path::new(&base).join("local.spotter.desktop").join("trainer"))
}

fn has_nvidia() -> bool {
    media::command("nvidia-smi").arg("-L").output().is_ok_and(|o| o.status.success())
}

fn environment(gpu: bool) -> Result<PathBuf> {
    Ok(home()?.join(if gpu { "env-gpu" } else { "env-cpu" }))
}

/// Written last, so an interrupted install is started again.
fn wanted() -> String {
    format!("{PYTHON} {} {}", TORCH.join(" "), PACKAGES.join(" "))
}

pub fn tools() -> Result<Tools> {
    let gpu = has_nvidia();
    let installed = std::fs::read_to_string(environment(gpu)?.join("ready")).is_ok_and(|s| s == wanted());
    Ok(Tools { gpu, installed, download_gb: if gpu { 3.0 } else { 0.5 } })
}

/// The script and the upstream model code: installed beside the program, or in the source tree.
fn script() -> Result<PathBuf> {
    let beside = std::env::current_exe().ok().and_then(|p| Some(p.parent()?.join("trainer")));
    let source = cfg!(debug_assertions).then(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("trainer"));
    beside
        .into_iter()
        .chain(source)
        .map(|dir| dir.join("spotter_train.py"))
        .find(|path| path.is_file())
        .context("the training files are missing; reinstall Spotter")
}

/// Stops a program and whatever it started.
fn stop(child: &mut Child) {
    let _ = media::command("taskkill").args(["/T", "/F", "/PID", &child.id().to_string()]).output();
    let _ = child.kill();
    let _ = child.wait();
}

/// Runs to the end, handing over each line of output, unless cancelled.
fn run_lines(mut command: Command, cancel: &AtomicBool, mut line: impl FnMut(&str)) -> Result<bool> {
    let mut child = command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let (send, receive) = channel::<(bool, String)>();
    let pipes: [(bool, Box<dyn std::io::Read + Send>); 2] = [
        (false, Box::new(child.stdout.take().expect("piped"))),
        (true, Box::new(child.stderr.take().expect("piped"))),
    ];
    for (is_error, pipe) in pipes {
        let send = send.clone();
        std::thread::spawn(move || {
            for text in BufReader::new(pipe).lines().map_while(Result::ok) {
                if send.send((is_error, text)).is_err() {
                    break;
                }
            }
        });
    }
    drop(send);
    let mut errors: Vec<String> = Vec::new();
    loop {
        if cancel.load(Ordering::Relaxed) {
            stop(&mut child);
            bail!("training cancelled");
        }
        match receive.recv_timeout(Duration::from_millis(200)) {
            Ok((false, text)) => line(&text),
            Ok((true, text)) => {
                errors.push(text);
                if errors.len() > 5 {
                    errors.remove(0);
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    let status = child.wait()?;
    ensure!(status.success() || !errors.iter().any(|e| !e.trim().is_empty()), "{}", errors.join("\n"));
    Ok(status.success())
}

fn install(gpu: bool, cancel: &AtomicBool, say: &mut dyn FnMut(Value)) -> Result<()> {
    let folder = environment(gpu)?;
    let python = folder.join("Scripts").join("python.exe");
    let index = format!("https://download.pytorch.org/whl/{}", if gpu { "cu121" } else { "cpu" });
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(home()?)?;
    let uv = |args: &[&str]| {
        let mut command = media::command("uv");
        command.args(args);
        command
    };

    let mut create = uv(&["venv", "--python", PYTHON, "--python-preference", "only-managed"]);
    create.arg(&folder);
    let mut torch = uv(&["pip", "install", "--index-url", &index]);
    torch.args(TORCH).arg("--python").arg(&python);
    let mut rest = uv(&["pip", "install"]);
    rest.args(PACKAGES).arg("--python").arg(&python);

    let steps = [
        ("Installing Python", create),
        ("Downloading PyTorch (the large part)", torch),
        ("Installing the other training tools", rest),
    ];
    for (message, command) in steps {
        say(json!({ "stage": "setup", "message": message }));
        let done = run_lines(command, cancel, |_| {}).with_context(|| format!("{message} failed"))?;
        ensure!(done, "{message} failed");
    }
    std::fs::write(folder.join("ready"), wanted())?;
    Ok(())
}

/// The file name a new model gets. Keeps clear of the built-in models.
pub fn model_name(name: &str) -> Result<String> {
    let name = name.trim();
    ensure!(
        !name.is_empty() && name.len() <= 40 && name.chars().all(|c| c.is_alphanumeric() || " -_".contains(c)),
        "give the model a short name using letters, numbers, spaces, - or _"
    );
    ensure!(!name.to_lowercase().starts_with("rtdetrv2-"), "that name is used by the built-in models");
    Ok(name.to_owned())
}

pub struct Job<'a> {
    /// A COCO or YOLO training folder.
    pub dataset: &'a Path,
    pub name: &'a str,
    /// Passes over the pictures; chosen from their number when unset.
    pub epochs: Option<u32>,
    /// Allow downloading the training tools.
    pub install: bool,
    pub replace: bool,
}

/// Trains and adds the model to the list. Progress arrives as objects with a `stage`:
/// `setup`, `download`, `start`, `train`, `export`, `done`.
pub fn run(job: &Job, cancel: &AtomicBool, mut say: impl FnMut(Value)) -> Result<PathBuf> {
    let name = model_name(job.name)?;
    ensure!(job.dataset.is_dir(), "{} is not a folder", job.dataset.display());
    let folder = models::default_dirs().into_iter().next().context("APPDATA is not set")?;
    let out = folder.join(format!("{name}.onnx"));
    ensure!(job.replace || !out.exists(), "there is already a model called {name}");

    let tools = tools()?;
    if !tools.installed {
        ensure!(
            job.install,
            "the training tools are not installed yet (a one-off download of about {} GB)",
            tools.download_gb
        );
        install(tools.gpu, cancel, &mut say)?;
    }

    let work = home()?.join("work");
    let mut command = media::command(&environment(tools.gpu)?.join("Scripts").join("python.exe").to_string_lossy());
    command.args(["-I", "-B", "-u"]).arg(script()?);
    command.arg("--dataset").arg(job.dataset).arg("--out").arg(&out).arg("--work").arg(&work);
    command.arg("--weights").arg(home()?.join("rtdetrv2-s.pth"));
    if let Some(epochs) = job.epochs {
        command.args(["--epochs", &epochs.to_string()]);
    }
    let mut failure = None;
    let done = run_lines(command, cancel, |line| {
        let Ok(event) = serde_json::from_str::<Value>(line) else { return };
        if event["stage"] == "error" {
            failure = event["message"].as_str().map(String::from);
        } else {
            say(event);
        }
    });
    if let Some(message) = failure {
        bail!("{message}");
    }
    ensure!(done?, "training stopped unexpectedly; see {}", work.join("train.log").display());
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn model_names_stay_inside_the_models_folder() {
        assert_eq!(super::model_name(" Hard hats 2 ").unwrap(), "Hard hats 2");
        for bad in ["", "../x", "a/b", "a:b", "rtdetrv2-s", "x.onnx"] {
            assert!(super::model_name(bad).is_err(), "{bad}");
        }
    }
}
