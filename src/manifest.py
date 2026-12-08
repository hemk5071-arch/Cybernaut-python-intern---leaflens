"""
FR-01: Image Manifest & Quality Audit Module.
- Validates required schema fields:
  image_id, plant_species, label, capture_device, location_group, lighting_group, annotator, license
- Identifies exact duplicates (SHA-256 hash)
- Computes blur score (gradient energy / Laplacian-like variance) and brightness
- Flags label uncertainty
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

REQUIRED_FIELDS = [
    "image_id",
    "plant_species",
    "label",
    "capture_device",
    "location_group",
    "lighting_group",
    "annotator",
    "license",
]

BLUR_THRESHOLD = 18.0
DIM_THRESHOLD = 45.0


def compute_image_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def assess_image_quality(img: Image.Image) -> dict[str, float | bool]:
    """Compute blur score (edge gradient variance) and mean brightness on 224x224 grayscale."""
    gray = np.asarray(img.convert("L").resize((224, 224)), dtype=np.float32)
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    # Gradient energy variance as a dependency-free sharpness metric
    blur_score = float(0.5 * (np.var(gx) + np.var(gy)))
    brightness = float(np.mean(gray))
    is_blurry = blur_score < BLUR_THRESHOLD
    is_dim = brightness < DIM_THRESHOLD
    return {
        "blur_score": round(blur_score, 2),
        "brightness": round(brightness, 2),
        "is_blurry": is_blurry,
        "is_dim": is_dim,
        "quality_ok": not (is_blurry or is_dim),
    }


def build_manifest(metadata_csv: str | Path, output_csv: str | Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(metadata_csv)
    missing_cols = [c for c in REQUIRED_FIELDS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required manifest fields: {missing_cols}")

    hashes, blur_scores, brightness_vals, blurry_flags, dim_flags, quality_ok_flags = (
        [], [], [], [], [], []
    )
    for fp in df["file_path"]:
        hashes.append(compute_image_hash(fp))
        with Image.open(fp) as im:
            q = assess_image_quality(im)
        blur_scores.append(q["blur_score"])
        brightness_vals.append(q["brightness"])
        blurry_flags.append(q["is_blurry"])
        dim_flags.append(q["is_dim"])
        quality_ok_flags.append(q["quality_ok"])

    df["sha256"] = hashes
    df["is_duplicate"] = df.duplicated(subset=["sha256"], keep="first")
    df["blur_score"] = blur_scores
    df["brightness"] = brightness_vals
    df["is_blurry"] = blurry_flags
    df["is_dim"] = dim_flags
    df["quality_ok"] = quality_ok_flags
    if "label_uncertainty" not in df.columns:
        df["label_uncertainty"] = "certain"

    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
    return df
