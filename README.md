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
python scripts/build_labels.py      # per-frame labels and region split
python scripts/build_cache.py       # downsampled satellite maps and drone frames
python scripts/show_pairs.py        # visual check of training pairs
pytest
```

Region split (no region is shared between splits): train 01, 02, 03, 04, 08, 09 · val 06, 10 · test 05, 11.
Region 07 is excluded (30 frames, 47 m tall map, no attitude data).
