# Spotter feature list

Status: **Done** is in the app today. **P1** is next, useful to almost everyone. **P2** serves particular
use cases. **P3** is later or optional. Items marked P1 to P3 are proposals, not yet built.

## Done

- Open or drag in images and videos; queue several and detect them all
- RT-DETRv2 S, M, L and X; GPU (DirectML) or CPU; import your own RT-DETR ONNX model
- Boxes on images and playing video; timeline of object counts; frame stepping
- Filter by confidence and class without re-running
- Export video with boxes and labels drawn (MP4, audio kept); labels can be turned off
- Export annotated image, JSON, CSV
- Cancel a running job; automatic preview for formats the window cannot play
- One installer, fully offline
- Files, results and settings are remembered between launches until removed
- Add a whole folder; export every analysed file at once
- Analyse only part of a video
- Search results by class and count, across files and along a video (`spotter search`)
- Save and open named projects
- Sliced detection for small or distant objects; skip still footage
- Legend of objects and quantities, off by default, drawn into exported pictures and video
- Status chip for each file's job: queued, progress, done, stopped, failed, exporting
- Each object counted once where possible: repeat boxes removed, and objects that return are recognised by colour
- Objects not in the current frame are listed separately; click one to jump to it
- Privacy blur in exported pictures and video (check the result by eye)
- Save matching moments as clips; copy or move files by what is in them
- Training data export: COCO, YOLO and Pascal VOC
- Zones and counting lines: visitors, stay time, crossings by direction (`spotter areas`); heatmap
- Zoom and pan; pause and resume a video job; in-app licences screen
- Streaming support: live detection on webcam, RTSP, HTTP and HLS, with recording and alerts (`spotter live`)
- Stream addresses kept in the Files list alongside files
- Alerts by desktop notification (window) or webhook (window and command line)
- Find what you type: open-vocabulary detection with no training (OWL-ViT fast, OWLv2 accurate)
- Watch a folder and run a program on results or live matches (`spotter watch`)
- Delete wrong boxes and add missing ones; class-coloured counts over time on the timeline
- Train your own model from labelled pictures, on an NVIDIA card or the processor (`spotter train`)
- Agent skill file ([docs/SKILL.md](docs/SKILL.md))
- Object tracking with IDs in video, with estimated unique counts
- Command line (`spotter detect`, `export`, `models`, `info`, `schema`) for scripts
- MCP server (`spotter mcp`) for AI agents, limited to folders the user allows

## Agent and automation use

A script or an AI agent can detect, query and export without the window. See the README for usage.
Importing a model still needs the window.

### Later

- **P3:** local HTTP API for other programs, off by default and bound to this computer only

## App features

### P2

- Optional cloud training for people without an NVIDIA card

### P3, speed and polish

- Smaller quantised model, after measuring the accuracy loss
- Signed installer, updates

## Limits to plan around

- The built-in RT-DETR models know 80 everyday object classes. "Find what you type" covers other
  things, less reliably; faces, licence plates or factory defects may need a trained model.
- On an Intel Iris Xe the fastest model manages about 5 frames per second, so live camera input
  needs frame skipping.
- Missed detections leave people visible under privacy blur, so blurred output needs a human check.

## Suggested order

1. Local HTTP API, then a smaller model
2. Optional cloud training
