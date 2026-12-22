<p align="center">
  <img src="docs/images/logo.svg" alt="Spotter logo" width="128">
</p>

<h1 align="center">Spotter</h1>

<p align="center">
  <b>Offline object detection for images, video and CCTV.</b><br>
  Find, count, track and search what is in your footage, on your own computer.
</p>

<p align="center">
  <a href="LICENSE"><img alt="Licence: AGPL-3.0" src="https://img.shields.io/badge/licence-AGPL--3.0-blue"></a>
  <img alt="Platform: Windows 10 and 11" src="https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D4">
  <img alt="Built with Tauri and Rust" src="https://img.shields.io/badge/built%20with-Tauri%20%2B%20Rust-orange">
  <img alt="Model: RT-DETRv2" src="https://img.shields.io/badge/model-RT--DETRv2-8A2BE2">
</p>

<p align="center">
  <a href="https://github.com/dataforgetools/spotter/releases/latest">Download</a> ·
  <a href="#what-it-does">Features</a> ·
  <a href="#build">Build</a> ·
  <a href="#train-your-own-model">Train a model</a> ·
  <a href="#command-line">Command line</a> ·
  <a href="#ai-agents-mcp">MCP server</a> ·
  <a href="FEATURES.md">Roadmap</a>
</p>

![Spotter detecting and counting people on a street crossing](docs/images/spotter-detect.png)

Spotter is a desktop app for Windows that runs [RT-DETRv2](https://github.com/lyuwenyu/RT-DETR)
object detection (80 COCO classes) with ONNX Runtime and DirectML, so any DirectX 12 graphics card
works, including Intel and AMD, with a CPU fallback. No account and no cloud: your pictures and
video stay on your computer.

## What it is for

- **CCTV and security footage:** jump to every moment with a person or vehicle and save those clips
- **Footfall and traffic:** people counting, line-crossing counts, zones, dwell time and heatmaps
- **Live cameras:** watch a webcam or RTSP stream, record it and send alerts to a webhook
- **Privacy:** blur detected people and vehicles before sharing a video (check the result by eye)
- **Datasets:** auto-label pictures, fix the boxes, export COCO, YOLO or Pascal VOC
- **Custom objects:** type what to find, or fine-tune a model on your own labels
- **Automation and AI agents:** a command line and a built-in MCP server

## What it does

- Open or drag in images and videos; queue several and **Detect all**
- Boxes over the picture or playing video, with a clickable timeline of object counts
- Filter live by confidence and class (no need to re-run)
- Your files, their results and your settings are still there next time, until you remove them
- Track objects through video: each gets a number, and each class an estimated unique count
- Export an annotated image or MP4 (audio kept), or the detections as JSON / CSV
- Pick model size (the most accurate, X, is the default), GPU or CPU, and how many video frames per second to analyse
- **Detail** (sliced detection) for small or distant objects; **Skip still** to save time
- Analyse part of a video; search by class and count; save clips, or copy and move matching files
- Draw zones and counting lines; heatmap; zoom and pan; delete or add boxes
- **Add stream…** for an RTSP or other network address, or a webcam. It stays in the Files list;
  **Watch live** detects on it, with optional recording and an alert sound. A password typed into an
  address is hidden on screen but saved as plain text, including in saved projects
- Legend with counts, privacy blur, and COCO / YOLO / VOC export. Blur needs a check by eye
- Save and open projects; add a whole folder; export every file at once
- **Find what you type**: choose it as the model and list things, such as `forklift, hard hat`.
  The fast one suits video (about 1 s a frame on an Intel Iris Xe); the accurate one suits pictures
  (about 11 s). Scores are a rough match strength, so expect misses and false matches.
  On the command line: `spotter detect photo.jpg --model "find:forklift,hard hat"`
- Import your own RT-DETR ONNX export (class names from a `.txt` of the same name, one per line)

## Train your own model

1. Detect your pictures or videos (**Find what you type** can give the boxes names of your own),
   delete wrong boxes, add missed ones, then **Export → Training data → COCO** or **YOLO**.
2. Press **Train…**, choose that folder and name the model. It joins the model list when done.

![The training dialog](docs/images/spotter-train.png)

On the command line: `spotter train dataset/ --name "hard hats" --install`.

It fine-tunes RT-DETRv2 S, on an NVIDIA graphics card if there is one and otherwise on the
processor, where expect an hour or more. The first run downloads the training tools (about 0.5 GB,
or 3 GB for an NVIDIA card) into `%LOCALAPPDATA%\local.spotter.desktop\trainer`; training then
works offline, and your pictures never leave the computer. A few dozen labelled pictures is a
sensible start. Every box you miss teaches the model to miss it too.

Keys: `Ctrl+O` open, `Space` play/pause, `←` `→` previous/next analysed frame.

## Command line

The installer puts `spotter.exe` beside the app. It is not added to `PATH`, so call it by its full
path or add the folder yourself. `spotter --help` lists everything.

```sh
spotter detect photo.jpg
spotter detect clip.mp4 --summary --class person,car   # counts and time ranges
spotter detect clips/ --model m --out results.json     # a whole folder
spotter export clip.mp4 --results results.json --out annotated.mp4
spotter models
spotter info clip.mp4
spotter search results.json --class person --min-count 5
spotter clips clip.mp4 --results results.json --class truck --out clips/
spotter areas results.json --line "0,400 800,400" --zone "100,100 500,100 500,600"
spotter dataset --results results.json --format yolo --out dataset/
spotter live rtsp://camera/stream --class person --record door.mkv
spotter watch incoming/ --out results/
spotter train dataset/ --name "hard hats" --install
```

**Alerts.** In **Add stream…**, choose what to alert on, then tick the desktop notification, give a
webhook address, or both. On the command line use `--webhook <address>` with `live --class …` or
`watch`. The alert is posted as JSON (Slack and Discord addresses work), at most once every 30
seconds for a live stream. A webhook address saved in the window is stored as plain text.

[docs/SKILL.md](docs/SKILL.md) is a skill file that tells an AI agent how to use these.

JSON goes to standard output and progress to standard error. `--jsonl` writes one line per frame as it
is analysed. The format is described by [docs/results.schema.json](docs/results.schema.json)
(`spotter schema` prints it), and matches the app's JSON export. Existing files are only replaced with
`--force`. Exit codes: 0 success, 1 other error, 2 wrong arguments, 3 unreadable input, 4 model not
found, 5 inference failed.

## AI agents (MCP)

`spotter mcp --allow <folder>` is a [Model Context Protocol](https://modelcontextprotocol.io) server over
standard input and output. It can only read and write inside the folders given; repeat `--allow` for more.

For Claude Code:

```sh
claude mcp add spotter -- "C:\path\to\spotter.exe" mcp --allow "C:\Users\you\Videos"
```

For Claude Desktop (`claude_desktop_config.json`) and most other clients:

```json
{
  "mcpServers": {
    "spotter": {
      "command": "C:\\path\\to\\spotter.exe",
      "args": ["mcp", "--allow", "C:\\Users\\you\\Videos"]
    }
  }
}
```

Tools: `list_models`, `media_info`, `detect_image`, `start_video_job`, `job_status`, `cancel_job`,
`query_detections`, `get_frame`, `area_counts`, `export_results`. Results are kept until the server stops.

## Speed

Per frame on an Intel Iris Xe (i5-1245U), measured on two test photos:

| Model | GPU | CPU |
|---|---|---|
| S | 0.2 s | 0.4–0.6 s |
| M | 0.35–0.5 s | 1.3 s |
| L | 0.5 s | 1.7–1.9 s |
| X | 0.9–1.0 s | 2.6–2.9 s |

This is not real time on this hardware: at 5 fps sampling with model S, a minute of video takes about a minute.

## Needs

- Windows 10/11
- The installer you build includes ffmpeg, the Visual C++ runtime, ONNX Runtime and the models

## Download

**[Get the installer from the latest release](https://github.com/dataforgetools/spotter/releases/latest)**
(Windows 10 and 11, about 1.2 GB, models included). It is not code-signed, so Windows SmartScreen
warns about an unknown publisher: choose **More info → Run anyway** if you trust it.

## Build

Needs Rust, Node with pnpm, Python 3.11 with [uv](https://docs.astral.sh/uv/), and `cargo install tauri-cli`.

```sh
# 1. Native files: ONNX Runtime, DirectML, VC++ runtime, ffmpeg
python scripts/fetch_runtime.py
python scripts/fetch_open_models.py   # "Find what you type"

# 2. Models: clone upstream, then download weights and export to models/
git clone https://github.com/lyuwenyu/RT-DETR.git
uv venv .venv-export --python 3.11
uv pip install --python .venv-export torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-export pyyaml scipy onnx==1.16.2 onnxruntime packaging faster-coco-eval tensorboard pycocotools "numpy<2"
.venv-export/Scripts/python scripts/export_models.py

# 3. App
cd app
pnpm install
cargo tauri dev      # run
cargo tauri build    # installer in src-tauri/target/release/bundle/nsis/
```

The installer includes every `.onnx` file in `models/`; delete the sizes you do not want before building.

## Test

```sh
cd app/src-tauri
cargo test
# real models on CPU and GPU, video and exports:
SPOTTER_TEST_IMAGE=path/to/photo.jpg cargo test --test e2e -- --ignored --nocapture
```

## Layout

| Path | |
|---|---|
| `app/src/` | UI (TypeScript, no framework) |
| `app/src-tauri/src/` | `engine.rs` inference, `media.rs` decoding, `analyze.rs` jobs, `tracker.rs` tracking, `results.rs` output, `export.rs` drawing |
| | `lib.rs` app commands, `cli.rs` command line, `mcp.rs` MCP server |
| `scripts/` | model export and runtime download |

The installer bundles an LGPL build of FFmpeg as a separate program; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). If you publish an installer, also host the matching
FFmpeg and library sources next to it rather than relying on the upstream links staying up.

## Licence

Spotter's own code is [AGPL-3.0](LICENSE): if you change it and offer it to others, including as a
network service, you must publish your changes under the same licence.

Components keep their own licences: RT-DETRv2, OWL-ViT and OWLv2 are Apache-2.0, FFmpeg is LGPL,
ONNX Runtime is MIT, and DirectML and the Visual C++ runtime are Microsoft's. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The screenshot photo is a CC0 image,
["Pedestrians crossing the street in Barcelona"](https://commons.wikimedia.org/wiki/File:Pedestrians_crossing_the_street_in_Barcelona_DSF0993.jpg),
from Wikimedia Commons.
