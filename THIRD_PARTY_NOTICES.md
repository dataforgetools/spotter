# Third-party notices

Spotter's own code is AGPL-3.0 (`LICENSE`); its source is at https://github.com/dataforgetools/spotter.
The Rust and JavaScript libraries built into it are listed, with their licences, in
`licenses/LIBRARIES.txt`. Spotter also ships the components below. Their licence texts are in the folders named here.

## FFmpeg (LGPL v3)

`bin/ffmpeg.exe`, `bin/ffprobe.exe` and the `av*` / `sw*` DLLs beside them.
Copyright (c) 2000-2026 the FFmpeg developers. https://ffmpeg.org

Spotter runs FFmpeg as a separate program; it does not link to it. FFmpeg is not modified.
You may replace these files with your own build of FFmpeg.

| | |
|---|---|
| Version | n8.1.3-1018-g945159fc5b-20261130 |
| Source | https://github.com/FFmpeg/FFmpeg/tree/945159fc5b |
| Build scripts and dependency sources | https://github.com/BtbN/FFmpeg-Builds/tree/autobuild-2026-11-30-12-45 |
| Binary | `ffmpeg-n8.1.3-1018-g945159fc5b-win64-lgpl-shared-8.1.zip` from that release |
| SHA-256 | `ee25bbe9f737686b2184ff119cada3f3db3371e73d9a5839c63feaee84537d4e` |
| Configuration | run `bin/ffmpeg.exe -version`; built without `--enable-gpl` and `--enable-nonfree` |

The build includes further libraries, each under its own licence; the build scripts list them.
Licence texts: `bin/ffmpeg-LICENSE.txt` (LGPL v3) and `licenses/GPL-3.0.txt`, which the LGPL v3 builds on.

## RT-DETRv2 models (Apache-2.0)

`models/rtdetrv2-*.onnx`, converted to ONNX from the official COCO weights of
https://github.com/lyuwenyu/RT-DETR. Licence: `licenses/RT-DETR-Apache-2.0.txt`.

## OWL-ViT and OWLv2 models (Apache-2.0)

`models/open/*.onnx`: Google's `owlvit-base-patch32` and `owlv2-base-patch16-ensemble`, in the
half-precision ONNX conversions published at https://huggingface.co/Xenova, unmodified.
`models/open/clip-tokenizer.json` is the CLIP tokenizer published with them.
Licence: the Apache License 2.0, the same text as `licenses/RT-DETR-Apache-2.0.txt`.

## Training: RT-DETR code and uv

`trainer/` holds the model and training code from https://github.com/lyuwenyu/RT-DETR (Apache-2.0,
`licenses/RT-DETR-Apache-2.0.txt`), unmodified, beside Spotter's own `spotter_train.py`.
`bin/uv.exe` is uv 0.12.10 from https://github.com/astral-sh/uv, used under its Apache-2.0 option.
The first time a model is trained, uv downloads Python, PyTorch and other packages from their
publishers to this computer; Spotter does not ship them.

## ONNX Runtime (MIT), DirectML and Visual C++ runtime (Microsoft)

In `runtime/`, with the ONNX Runtime and DirectML licence texts beside them. The Visual C++
runtime DLLs are redistributable files under the Visual Studio licence terms.
