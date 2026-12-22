---
name: spotter
description: Find and count objects (people, vehicles, animals and 70 other everyday classes) in images, videos and live streams on this computer, with the `spotter` command line. Use when asked what is in a picture or video, how many of something there are, when something appears, or to blur, clip or export detections.
---

# Using Spotter

`spotter.exe` is in the Spotter install folder. It prints JSON on standard output and messages on
standard error. Nothing is sent off the computer.

## Start small

Videos produce a lot of output. Save it to a file and ask for summaries.

```sh
spotter detect clip.mp4 --summary                  # classes, counts, time ranges
spotter detect clip.mp4 --out results.json         # everything, to a file
spotter search results.json --class person --min-count 5
```

## Other jobs

```sh
spotter info clip.mp4                              # size, duration, frame rate
spotter export clip.mp4 --results results.json --out annotated.mp4 [--legend] [--blur] [--no-labels]
spotter clips clip.mp4 --results results.json --class truck --out clips/
spotter areas results.json --line "0,400 800,400"  # crossings; --zone "x,y x,y x,y"
spotter dataset --results results.json --format yolo --out dataset/
spotter live rtsp://camera/stream --class person --seconds 30
spotter watch incoming/ --out results/
# --webhook https://… on live or watch posts alerts there; only use an address the user gave you
spotter train dataset/ --name "hard hats"          # fine-tune on a COCO or YOLO folder
spotter --help                                     # every option
```

For things outside the 80 classes, use `--model "find:forklift,hard hat"` (`find-accurate:` for
still pictures: better, about ten times slower). The phrases become the class names.

Training takes an hour or more without an NVIDIA card, and the first run needs `--install`, a
download of 0.5 to 3 GB. Ask the user before doing either, and only train on boxes they have checked.

## Reading results honestly

- `max_in_frame` is the most seen at once. `unique` estimates different objects; it can count one
  twice after it has been hidden, so say "about".
- Distant or small objects are often missed. Try `--slices 2` before saying there are none.
- Blurred output needs a human check: anything missed stays visible.
- Exit codes: 2 wrong arguments, 3 unreadable input, 4 model not found, 5 inference failed.
