"""Fine-tune RT-DETRv2 S on a labelled folder and export it for Spotter.

    python spotter_train.py --dataset DIR --weights FILE.pth --out model.onnx --work DIR

The folder is one that Spotter writes: COCO (annotations.json, images/) or YOLO (classes.txt,
images/, labels/). Progress is printed as one JSON object per line; everything the underlying
libraries say goes to train.log in the work folder.
"""
import argparse
import contextlib
import json
import random
import shutil
import sys
import traceback
import urllib.request
from pathlib import Path

WEIGHTS_URL = "https://github.com/lyuwenyu/storage/releases/download/v0.2/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth"
HERE = Path(__file__).resolve().parent
# Installed, the upstream code sits beside this script; in the source tree it is the clone.
REPO = HERE if (HERE / "src").is_dir() else HERE.parents[2] / "RT-DETR" / "rtdetrv2_pytorch"

OUT = sys.stdout


def say(**event):
    print(json.dumps(event), file=OUT, flush=True)


class Problem(Exception):
    """Something the person can fix; shown without a traceback."""


def read_coco(folder):
    from PIL import Image

    data = json.loads((folder / "annotations.json").read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in data["categories"]}
    order = sorted(names)
    images = {}
    for image in data["images"]:
        path = folder / "images" / image["file_name"]
        with Image.open(path) as picture:
            images[image["id"]] = (path, picture.size, [])
    for a in data["annotations"]:
        if not a.get("iscrowd"):
            images[a["image_id"]][2].append((order.index(a["category_id"]), a["bbox"]))
    return [names[i] for i in order], list(images.values())


def read_yolo(folder):
    from PIL import Image

    names = [n.strip() for n in (folder / "classes.txt").read_text(encoding="utf-8").splitlines() if n.strip()]
    images = []
    for path in sorted((folder / "images").iterdir()):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        with Image.open(path) as picture:
            width, height = picture.size
        boxes = []
        labels = folder / "labels" / f"{path.stem}.txt"
        for row in labels.read_text(encoding="utf-8").splitlines() if labels.exists() else []:
            if not row.strip():
                continue
            index, cx, cy, w, h = row.split()[:5]
            w, h = float(w) * width, float(h) * height
            boxes.append((int(index), [float(cx) * width - w / 2, float(cy) * height - h / 2, w, h]))
        images.append((path, (width, height), boxes))
    return names, images


def read_dataset(folder):
    if (folder / "annotations.json").is_file():
        names, images = read_coco(folder)
    elif (folder / "classes.txt").is_file():
        names, images = read_yolo(folder)
    else:
        raise Problem("This is not a training folder. Choose one saved as COCO or YOLO training data.")
    boxes = [b for _, _, found in images for b in found]
    if not boxes:
        raise Problem("The folder has no boxes to learn from.")
    if any(not 0 <= index < len(names) for index, _ in boxes):
        raise Problem("A box refers to a class that is not in the class list.")
    return names, images


def write_split(path, names, images):
    """COCO with class numbers from 0, which the trainer takes as they are."""
    data = {"images": [], "annotations": [], "categories": [{"id": i, "name": n} for i, n in enumerate(names)]}
    for number, (source, (width, height), boxes) in enumerate(images, 1):
        data["images"].append({"id": number, "file_name": source.name, "width": width, "height": height})
        for index, box in boxes:
            data["annotations"].append({
                "id": len(data["annotations"]) + 1, "image_id": number, "category_id": index,
                "bbox": box, "area": box[2] * box[3], "iscrowd": 0,
            })
    path.write_text(json.dumps(data), encoding="utf-8")


def configure(work, pictures, train_count, names, epochs, gpu):
    """The upstream S recipe, cut down to suit a small set of your own pictures."""
    batch = min(8 if gpu else 4, train_count)
    steps = epochs * -(-train_count // batch)
    loader = {
        "dataset": {"img_folder": str(pictures), "ann_file": ""},
        "num_workers": 0,
        "drop_last": False,
        "total_batch_size": batch,
    }
    config = {
        "__include__": [str(REPO / "configs" / "rtdetrv2" / "rtdetrv2_r18vd_120e_coco.yml")],
        "output_dir": str(work / "output"),
        "num_classes": len(names),
        "remap_mscoco_category": False,
        "epoches": epochs,
        "use_amp": gpu,
        "use_ema": False,
        "sync_bn": False,
        "checkpoint_freq": 100000,
        "print_freq": 1,
        "lr_warmup_scheduler": {"warmup_duration": max(1, min(100, steps // 5))},
        # On a CPU the backbone stays as it came: much quicker, and it already sees well.
        "PResNet": {"pretrained": False, "freeze_at": -1 if gpu else 4, "freeze_norm": True},
        "train_dataloader": json.loads(json.dumps(loader)),
        "val_dataloader": json.loads(json.dumps(loader)),
    }
    config["train_dataloader"]["dataset"]["ann_file"] = str(work / "train.json")
    config["train_dataloader"]["dataset"]["transforms"] = {"policy": {"epoch": max(1, int(epochs * 0.8))}}
    config["train_dataloader"]["collate_fn"] = {"scales": None}
    config["val_dataloader"]["dataset"]["ann_file"] = str(work / "val.json")
    path = work / "config.yml"
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")  # JSON is also YAML
    return path


def fetch_weights(path):
    if path.is_file():
        return
    say(stage="download", message="Downloading the starting model (about 80 MB)")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    urllib.request.urlretrieve(WEIGHTS_URL, partial)
    partial.replace(path)


def train(args, log):
    dataset, work, out = (Path(p).resolve() for p in (args.dataset, args.work, args.out))
    names, images = read_dataset(dataset)
    fetch_weights(Path(args.weights).resolve())

    shutil.rmtree(work / "output", ignore_errors=True)
    random.Random(0).shuffle(images)
    held_out = len(images) // 5 if len(images) >= 10 else 0
    checked, learnt = images[:held_out], images[held_out:]
    write_split(work / "train.json", names, learnt)
    write_split(work / "val.json", names, checked or learnt)

    sys.path.insert(0, str(REPO))
    import torch
    from src.core import YAMLConfig
    from src.solver import TASKS
    from src.solver.det_engine import evaluate, train_one_epoch

    gpu = torch.cuda.is_available()
    # Enough passes for a small set without taking all day on a large one.
    epochs = args.epochs or max(10, min(60, 3000 // len(learnt)))
    config = configure(work, images[0][0].parent, len(learnt), names, epochs, gpu)
    say(stage="start", device="gpu" if gpu else "cpu", classes=names, pictures=len(learnt),
        checked=held_out, epochs=epochs)

    cfg = YAMLConfig(str(config), tuning=str(Path(args.weights).resolve()), seed=0)
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.train()
    best, checkpoint = -1.0, work / "best.pth"
    for epoch in range(epochs):
        solver.train_dataloader.set_epoch(epoch)
        stats = train_one_epoch(
            solver.model, solver.criterion, solver.train_dataloader, solver.optimizer, solver.device, epoch,
            max_norm=cfg.clip_max_norm, print_freq=cfg.print_freq, ema=None, scaler=solver.scaler,
            lr_warmup_scheduler=solver.lr_warmup_scheduler, writer=None)
        score = None
        # Checking costs time, so not after every pass.
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            result, _ = evaluate(solver.model, solver.criterion, solver.postprocessor,
                                 solver.val_dataloader, solver.evaluator, solver.device)
            score = result["coco_eval_bbox"][1]  # share found at half overlap
            if score >= best:
                best = score
                torch.save({"model": solver.model.state_dict()}, checkpoint)
        log.flush()
        say(stage="train", epoch=epoch + 1, epochs=epochs, loss=round(float(stats["loss"]), 3),
            score=None if score is None else round(max(score, 0.0), 3))

    say(stage="export", message="Saving the model")
    export(config, checkpoint, work / "model.onnx")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    shutil.move(work / "model.onnx", out)
    say(stage="done", model=str(out), classes=names, score=round(max(best, 0.0), 3), checked=held_out)


def export(config, checkpoint, out):
    """The same export that makes the built-in models."""
    import runpy

    argv = sys.argv
    sys.argv = ["export_onnx.py", "-c", str(config), "-r", str(checkpoint), "-o", str(out), "--check"]
    try:
        runpy.run_path(str(REPO / "tools" / "export_onnx.py"), run_name="__main__")
    finally:
        sys.argv = argv


def main():
    parser = argparse.ArgumentParser()
    for name in ("dataset", "weights", "out", "work"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--epochs", type=int, default=0, help="0 chooses from the number of pictures")
    args = parser.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "train.log", "w", encoding="utf-8") as log:
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                train(args, log)
        except Problem as problem:
            say(stage="error", message=str(problem))
            sys.exit(3)
        except BaseException as error:
            traceback.print_exc(file=log)
            say(stage="error", message=f"{type(error).__name__}: {error}. Details are in {work / 'train.log'}")
            sys.exit(1)


if __name__ == "__main__":
    main()
