"""Download official RT-DETRv2 COCO weights and export them to ONNX.

    uv venv .venv-export --python 3.11
    uv pip install --python .venv-export torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python .venv-export pyyaml scipy onnx==1.16.2 onnxruntime packaging faster-coco-eval tensorboard pycocotools "numpy<2"
    .venv-export/Scripts/python scripts/export_models.py
"""
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "RT-DETR" / "rtdetrv2_pytorch"
WEIGHTS = ROOT / "weights"
MODELS = ROOT / "models"
BASE = "https://github.com/lyuwenyu/storage/releases/download"

# name -> (config, checkpoint url)
ZOO = {
    "rtdetrv2-s": ("rtdetrv2_r18vd_120e_coco", f"{BASE}/v0.2/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth"),
    "rtdetrv2-m": ("rtdetrv2_r50vd_m_7x_coco", f"{BASE}/v0.1/rtdetrv2_r50vd_m_7x_coco_ema.pth"),
    "rtdetrv2-l": ("rtdetrv2_r50vd_6x_coco", f"{BASE}/v0.1/rtdetrv2_r50vd_6x_coco_ema.pth"),
    "rtdetrv2-x": ("rtdetrv2_r101vd_6x_coco", f"{BASE}/v0.1/rtdetrv2_r101vd_6x_coco_from_paddle.pth"),
}

WEIGHTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

for name in sys.argv[1:] or ZOO:
    config, url = ZOO[name]
    out = MODELS / f"{name}.onnx"
    if out.exists():
        print(f"{name}: already exported")
        continue
    ckpt = WEIGHTS / url.rsplit("/", 1)[1]
    if not ckpt.exists():
        print(f"{name}: downloading {url}", flush=True)
        part = ckpt.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.rename(ckpt)
    print(f"{name}: exporting", flush=True)
    subprocess.run(
        [sys.executable, str(REPO / "tools" / "export_onnx.py"),
         "-c", str(REPO / "configs" / "rtdetrv2" / f"{config}.yml"),
         "-r", str(ckpt), "-o", str(out), "--check",
         # the backbone would otherwise fetch ImageNet weights we immediately overwrite
         "-u", "PResNet.pretrained=False"],
        check=True,
    )
