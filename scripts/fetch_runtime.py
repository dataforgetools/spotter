"""Collect the native files the app ships with: ONNX Runtime, DirectML, the Visual C++
runtime and ffmpeg, so that installing the app is the only step.

    python scripts/fetch_runtime.py
"""
import hashlib
import io
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

TAURI = Path(__file__).resolve().parent.parent / "app" / "src-tauri"
OUT = TAURI / "runtime"
BIN = TAURI / "bin"

# LGPL build with shared libraries, pinned to a month-end release (those are kept for years).
# It has no libx264; the app encodes with Windows' own H.264 encoder (h264_mf).
FFMPEG_URL = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/"
    "ffmpeg-n8.1.3-1018-g945159fc5b-win64-lgpl-shared-8.1.zip"
)
FFMPEG_SHA256 = "ee25bbe9f737686b2184ff119cada3f3db3371e73d9a5839c63feaee84537d4e"

# onnxruntime.dll needs these, and a freshly installed Windows may not have them.
VC_RUNTIME = ["msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"]

# (package, version, {path inside the package: file name to write})
PACKAGES = [
    ("microsoft.ml.onnxruntime.directml", "1.24.4", {
        "runtimes/win-x64/native/onnxruntime.dll": "onnxruntime.dll",
        "LICENSE": "onnxruntime-LICENSE.txt",
    }),
    ("microsoft.ai.directml", "1.15.4", {
        "bin/x64-win/DirectML.dll": "DirectML.dll",
        "LICENSE.txt": "DirectML-LICENSE.txt",
    }),
]

OUT.mkdir(parents=True, exist_ok=True)
for package, version, files in PACKAGES:
    if all((OUT / name).exists() for name in files.values()):
        print(f"{package} {version}: already present")
        continue
    url = f"https://api.nuget.org/v3-flatcontainer/{package}/{version}/{package}.{version}.nupkg"
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for inside, name in files.items():
        (OUT / name).write_bytes(archive.read(inside))

system32 = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32"
for name in VC_RUNTIME:
    shutil.copy2(system32 / name, OUT / name)

BIN.mkdir(parents=True, exist_ok=True)
if (BIN / "ffmpeg.exe").exists() and (BIN / "ffmpeg-LICENSE.txt").exists():
    print("ffmpeg: already present")
else:
    print(f"downloading {FFMPEG_URL}")
    with urllib.request.urlopen(FFMPEG_URL) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != FFMPEG_SHA256:
        raise SystemExit("ffmpeg download does not match the expected checksum")
    archive = zipfile.ZipFile(io.BytesIO(data))
    for member in archive.namelist():
        inside = member.split("/", 1)[-1]  # drop the versioned top folder
        name = inside.rsplit("/", 1)[-1]
        if inside == "LICENSE.txt":
            (BIN / "ffmpeg-LICENSE.txt").write_bytes(archive.read(member))
        elif inside.startswith("bin/") and (name.endswith(".dll") or name in ("ffmpeg.exe", "ffprobe.exe")):
            (BIN / name).write_bytes(archive.read(member))

# uv installs the training tools the first time someone trains a model.
UV_VERSION = "0.12.10"
UV_URL = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-x86_64-pc-windows-msvc.zip"
UV_SHA256 = "f65744f94072152b1f86ba2aace4d01f1124d9a8ecb235805039e3718c36cac2"

if (BIN / "uv.exe").exists():
    print("uv: already present")
else:
    print(f"downloading {UV_URL}")
    with urllib.request.urlopen(UV_URL) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != UV_SHA256:
        raise SystemExit("uv download does not match the expected checksum")
    (BIN / "uv.exe").write_bytes(zipfile.ZipFile(io.BytesIO(data)).read("uv.exe"))
