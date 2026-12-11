# GPS-Denied UAV Visual Localization

Estimate a drone's position without GPS by matching its downward-facing camera frames
against a pre-computed satellite map, designed to run on a CPU-only Raspberry Pi 5.

**Status:** work in progress — data pipeline done, model training next.

## Data

[UAV-VisLoc](https://github.com/IntelliSensing/UAV-VisLoc) — 11 regions, drone frames with GPS/attitude
labels and a georeferenced satellite map per region. Point `GPSUAV_DATA` at the extracted dataset.

## Pipeline

```bash
pip install -r requirements.txt
python scripts/explore_dataset.py   # per-region stats, flight tracks, sample pairs
python scripts/estimate_motion.py   # ground scale + true heading from consecutive frames
python scripts/build_cache.py       # downsampled satellite maps and drone frames
python scripts/build_labels.py      # per-frame labels, quality scores and region split
python scripts/show_pairs.py        # visual check of training pairs and texture scores
python scripts/evaluate.py --baseline --split val   # untrained DINOv2 reference
python scripts/train.py             # contrastive fine-tuning, best checkpoint by val R@1
python scripts/evaluate.py --checkpoint outputs/runs/<run>/best.pt --split test --scale-errors 0 -0.15 0.15
pytest
```

Region split (no region is shared between splits): train 01, 02, 03, 04, 08, 09 · val 06, 10 · test 05, 11.
Region 07 is excluded (30 frames, 47 m tall map, no attitude data).

## Data correction

The published labels of region 06 are misaligned for frames 99–184: each image belongs to the
GPS/attitude row six frames later. The region's CSV is not in time order, and the six rows just before
this segment are ground-level records that are not part of the flight. A retrieval model that never saw
region 06 placed these frames ~350 m ahead along track (median error 376 m). Pairing each image with
row n+6 brought the error down to 45 m, while every other flight leg fits best with no shift. The
correction lives in `LABEL_SHIFTS` (`src/gpsuav/dataset.py`). Frames that were re-paired are flagged
`label_fixed`.

## Evaluation protocol

Only what a drone knows in the field is used: the query is rotated by the raw compass heading,
the satellite database covers the whole region map on a regular grid, and the disk size comes from
a simulated altimeter with a systematic error. A retrieval is correct within 100 m of the GPS label.
