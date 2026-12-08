"""
PlantDoc Dataset Loader for LeafLens (ML-08).
Downloads `abdulhasibuddin/plant-doc-dataset` via kagglehub and builds
`raw_metadata.csv` with the required FR-01 manifest schema.
"""
from __future__ import annotations

from pathlib import Path
import kagglehub
import numpy as np
import pandas as pd
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _infer_lighting_group(img_path: Path) -> str:
    """Infer lighting condition from image brightness & warm/cool channel balance."""
    with Image.open(img_path) as im:
        arr = np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.float32)
    brightness = float(arr.mean())
    r_mean, _, b_mean = float(arr[:, :, 0].mean()), float(arr[:, :, 1].mean()), float(arr[:, :, 2].mean())
    if brightness < 85.0:
        return "dim_cluttered"
    if (r_mean - b_mean) > 18.0:
        return "warm_indoor"
    return "daylight"


def load_plantdoc_dataset(output_dir: str | Path, top_k_classes: int = 4) -> pd.DataFrame:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = Path(kagglehub.dataset_download("abdulhasibuddin/plant-doc-dataset"))
    plantdoc_dir = dataset_root / "PlantDoc-Dataset"
    if not plantdoc_dir.exists():
        plantdoc_dir = dataset_root

    # Collect all image paths across train/ and test/
    class_files: dict[str, list[tuple[str, Path]]] = {}
    for split_name in ("train", "test"):
        split_dir = plantdoc_dir / split_name
        if not split_dir.exists():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            files = [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
            if files:
                class_files.setdefault(cls_dir.name, []).extend((split_name, f) for f in files)

    # Select top_k_classes by image count to satisfy 3-5 visual categories (SRS Section 04)
    selected_classes = [
        cls_name
        for cls_name, _ in sorted(class_files.items(), key=lambda kv: len(kv[1]), reverse=True)[:top_k_classes]
    ]

    records = []
    idx = 0
    for cls_name in selected_classes:
        species = cls_name.split()[0].replace("_", " ")
        for split_name, img_path in class_files[cls_name]:
            lighting = _infer_lighting_group(img_path)
            records.append({
                "image_id": f"pd_{idx:04d}_{img_path.name}",
                "file_path": str(img_path),
                "plant_id": f"{cls_name[:4].upper()}_{split_name}_{idx // 3:03d}",
                "plant_species": species,
                "label": cls_name,
                "capture_device": "PlantDoc_Web_Mixed",
                "location_group": f"PlantDoc_{split_name}",
                "lighting_group": lighting,
                "annotator": "PlantDoc_Dataset",
                "label_uncertainty": "certain",
                "license": "CC-BY-4.0 (PlantDoc / Kaggle)",
            })
            idx += 1

    df = pd.DataFrame(records)
    df.to_csv(output_dir / "raw_metadata.csv", index=False)
    return df


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent / "data"
    df = load_plantdoc_dataset(base)
    print(f"Loaded {len(df)} PlantDoc images across {df['label'].nunique()} classes into {base}")
