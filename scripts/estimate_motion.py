"""Measure each frame's ground scale and true image heading from consecutive drone frames.

Why: `height` in the CSV is above sea level, so the ground footprint of a frame is unknown,
and the compass heading (Phi1) can be off by tens of degrees. Consecutive frames from the same
camera match reliably, which gives both quantities without any satellite data:

  * SIFT + RANSAC similarity between frame i and i+1 -> where the camera moved, in frame-i pixels.
  * metres per pixel = GPS distance / pixel displacement  -> footprint = m/px * image width.
  * the camera moved along the GPS course; the direction of that motion in the image tells
    which compass direction the top of the image points to  -> image heading.

Output: outputs/labels/motion.csv (one row per consecutive pair that matched well).
"""

from __future__ import annotations

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpsuav.dataset import REGIONS, load_frames  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "labels"
REDUCE = 4  # JPEG decoded at 1/4 resolution: ~1000 px wide, plenty for frame-to-frame matching
MIN_INLIERS = 40
MIN_STEP_M = 20  # ignore near-stationary pairs (hover, take-off)


def course_deg(lat1, lon1, lat2, lon2) -> float:
    """Initial great-circle bearing, clockwise from north."""
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(x, y)) % 360


def distance_m(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(a))


def wrap(deg):
    return (np.asarray(deg) + 180) % 360 - 180


def process_region(region: str) -> pd.DataFrame:
    """Match all consecutive pairs of a region; cached per region so a crash loses nothing."""
    cached = OUT / f"motion_{region}.csv"
    if cached.exists():
        return pd.read_csv(cached, dtype={"region": str})
    df = load_frames(region)
    sift = cv2.SIFT_create(nfeatures=3000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    rows, prev = [], None
    for i, f in df.iterrows():
        img = cv2.imread(str(f.path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        kp, des = sift.detectAndCompute(img, None)
        cur = (kp, des, img.shape, f)
        if prev is not None:
            row = match_pair(prev, cur, matcher)
            if row:
                rows.append(row)
        prev = cur
    res = pd.DataFrame(rows)
    res.to_csv(cached, index=False)
    return res


def match_pair(a, b, matcher) -> dict | None:
    kp_a, des_a, shape, fa = a
    kp_b, des_b, _, fb = b
    step = distance_m(fa.lat, fa.lon, fb.lat, fb.lon)
    if step < MIN_STEP_M or des_a is None or des_b is None:
        return None
    good = [k[0] for k in matcher.knnMatch(des_a, des_b, k=2) if len(k) == 2 and k[0].distance < 0.75 * k[1].distance]
    if len(good) < MIN_INLIERS:
        return None
    pa = np.float32([kp_a[m.queryIdx].pt for m in good])
    pb = np.float32([kp_b[m.trainIdx].pt for m in good])
    A, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if A is None or inl.sum() < MIN_INLIERS:
        return None
    # The centre of frame b, mapped back into frame a = where the camera moved to, in frame-a pixels.
    h, w = shape
    M = np.vstack([A, [0, 0, 1]])
    cx, cy = (np.linalg.inv(M) @ [w / 2, h / 2, 1])[:2]
    dx, dy = cx - w / 2, cy - h / 2
    disp_px = math.hypot(dx, dy) * REDUCE  # in full-resolution pixels
    # Angle of the motion inside the image, clockwise from image-up.
    motion_in_image = math.degrees(math.atan2(dx, -dy))
    course = course_deg(fa.lat, fa.lon, fb.lat, fb.lon)
    return {
        "region": fa.region, "filename": fa.filename, "next": fb.filename,
        "step_m": step, "disp_px": disp_px, "m_per_px": step / disp_px,
        "scale_change": math.hypot(A[0, 0], A[1, 0]),
        "rot_deg": math.degrees(math.atan2(A[1, 0], A[0, 0])),
        "course": course, "heading_img": (course - motion_in_image) % 360,
        "phi1": fa.Phi1, "inliers": int(inl.sum()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    regions = [r for r in REGIONS if r != "07"]
    with ProcessPoolExecutor(max_workers=6) as pool:
        parts = list(pool.map(process_region, regions))
    res = pd.concat(parts, ignore_index=True)
    res.to_csv(OUT / "motion.csv", index=False)

    res["heading_err"] = wrap(res.phi1 - res.heading_img)
    summary = res.groupby("region").agg(
        pairs=("filename", "size"),
        m_per_px_med=("m_per_px", "median"),
        m_per_px_iqr=("m_per_px", lambda s: s.quantile(0.75) - s.quantile(0.25)),
        phi1_err_med=("heading_err", "median"),
        phi1_err_abs_p90=("heading_err", lambda s: s.abs().quantile(0.9)),
    )
    frames = {r: load_frames(r) for r in regions}
    summary["frames"] = [len(frames[r]) for r in summary.index]
    summary["footprint_w_m"] = [summary.m_per_px_med[r] * (3976 if r not in ("05", "10") else 3000) for r in summary.index]
    summary["height_asl_med"] = [frames[r].height.median() for r in summary.index]
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
