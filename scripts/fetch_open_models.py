"""Download the models behind "Find what you type": Google's OWL-ViT and OWLv2 (Apache-2.0),
as half-precision ONNX files converted by Xenova.

    python scripts/fetch_open_models.py
"""
import hashlib
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "models" / "open"
HUB = "https://huggingface.co/Xenova/{}/resolve/main/{}"

# (repository, path in it, file name to write, SHA-256)
FILES = [
    ("owlvit-base-patch32", "onnx/model_fp16.onnx", "owlvit-base-patch32.onnx",
     "9b555440a1cefc763fad364ece74a2d22717d7263090517c30794a18a888cf6a"),
    ("owlv2-base-patch16-ensemble", "onnx/model_fp16.onnx", "owlv2-base-patch16-ensemble.onnx",
     "b4fd052ff889670f36fdab21476a9686d93f6e8cfc8c1df1b9e44f3f503b175b"),
    ("owlvit-base-patch32", "tokenizer.json", "clip-tokenizer.json",
     "50b24e94079fb11cb1503f65fef0ed08044186a1cd118c79683991554d9a5b23"),
]


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


OUT.mkdir(parents=True, exist_ok=True)
for repository, path, name, expected in FILES:
    target = OUT / name
    if target.exists() and digest(target) == expected:
        print(f"{name}: already present")
        continue
    partial = target.with_suffix(".part")
    print(f"downloading {name}")
    urllib.request.urlretrieve(HUB.format(repository, path), partial)
    if digest(partial) != expected:
        partial.unlink()
        raise SystemExit(f"{name}: the download does not match its expected checksum")
    partial.replace(target)
