"""
Synthetic Leaf Dataset Generator for LeafLens (ML-08).
Generates 4 visual categories across multiple plants, capture devices, and lighting conditions,
plus intentional duplicates and blurry images to test FR-01, FR-03, AT-01, AT-02, and AT-03.
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

CLASSES = ["Healthy", "Nitrogen_Deficiency", "Leaf_Spot", "Powdery_Mildew"]
DEVICES = ["Phone_A", "Phone_B", "DSLR_Lab"]
LIGHTINGS = ["daylight", "warm_indoor", "dim_cluttered"]
LOCATIONS = ["Greenhouse_1", "Field_North", "Lab_Bench"]


def _make_leaf_image(
    label: str,
    lighting: str,
    device: str,
    rng: np.random.Generator,
    blur: bool = False,
    size: tuple[int, int] = (224, 224),
) -> Image.Image:
    w, h = size
    # Background depends on lighting
    if lighting == "daylight":
        bg = (220, 235, 220)
    elif lighting == "warm_indoor":
        bg = (235, 215, 190)
    else:  # dim_cluttered
        bg = (55, 52, 48)

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Add clutter for dim_cluttered
    if lighting == "dim_cluttered":
        for _ in range(18):
            x0, y0 = rng.integers(0, w - 20, size=2)
            x1, y1 = x0 + rng.integers(10, 45), y0 + rng.integers(10, 45)
            c = tuple(int(v) for v in rng.integers(30, 90, size=3))
            draw.rectangle([x0, y0, x1, y1], fill=c)

    # Base leaf color by class
    if label == "Healthy":
        leaf_color = [45, 145, 55]
    elif label == "Nitrogen_Deficiency":
        leaf_color = [165, 175, 55]  # yellowish-green
    elif label == "Leaf_Spot":
        leaf_color = [55, 130, 50]
    else:  # Powdery_Mildew
        leaf_color = [75, 135, 75]

    # Device color shift (AT-03: warmer colors on Phone_B)
    if device == "Phone_B":
        leaf_color[0] = min(255, leaf_color[0] + 22)
        leaf_color[2] = max(0, leaf_color[2] - 12)

    # Lighting shift
    if lighting == "warm_indoor":
        leaf_color[0] = min(255, leaf_color[0] + 18)
        leaf_color[1] = min(255, leaf_color[1] + 8)
    elif lighting == "dim_cluttered":
        leaf_color = [max(10, int(c * 0.55)) for c in leaf_color]

    # Draw leaf oval
    margin_x = int(rng.integers(28, 42))
    margin_y = int(rng.integers(20, 35))
    draw.ellipse([margin_x, margin_y, w - margin_x, h - margin_y], fill=tuple(leaf_color))

    # Midrib vein
    draw.line([(w // 2, margin_y + 10), (w // 2, h - margin_y - 10)], fill=(30, 95, 35), width=3)

    # Disease/stress marks
    if label == "Leaf_Spot":
        for _ in range(int(rng.integers(6, 14))):
            cx = int(rng.integers(margin_x + 15, w - margin_x - 15))
            cy = int(rng.integers(margin_y + 15, h - margin_y - 15))
            r = int(rng.integers(4, 11))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(85, 45, 25))
    elif label == "Powdery_Mildew":
        for _ in range(int(rng.integers(8, 16))):
            cx = int(rng.integers(margin_x + 15, w - margin_x - 15))
            cy = int(rng.integers(margin_y + 15, h - margin_y - 15))
            r = int(rng.integers(6, 15))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(225, 225, 220))

    # Sensor noise
    arr = np.array(img, dtype=np.int16)
    noise = rng.normal(0, 6, size=arr.shape).astype(np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=4.5))
    return img


def generate_dataset(output_dir: str | Path, n_plants_per_class: int = 12, seed: int = 42) -> pd.DataFrame:
    output_dir = Path(output_dir)
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    records = []
    idx = 0

    for cls in CLASSES:
        for p in range(n_plants_per_class):
            plant_id = f"{cls[:3].upper()}_P{p:02d}"
            location = LOCATIONS[p % len(LOCATIONS)]
            # Each plant photographed across multiple lightings/devices (AT-01)
            for lighting in LIGHTINGS:
                device = DEVICES[(p + LIGHTINGS.index(lighting)) % len(DEVICES)]
                is_blur = bool(rng.random() < 0.06)
                uncertain = bool(rng.random() < 0.05)

                img = _make_leaf_image(cls, lighting, device, rng, blur=is_blur)
                image_id = f"img_{idx:04d}.png"
                img_path = img_dir / image_id
                img.save(img_path)

                records.append({
                    "image_id": image_id,
                    "file_path": str(img_path),
                    "plant_id": plant_id,
                    "plant_species": "Solanum lycopersicum",
                    "label": cls,
                    "capture_device": device,
                    "location_group": location,
                    "lighting_group": lighting,
                    "annotator": f"Student_{(idx % 3) + 1}",
                    "label_uncertainty": "uncertain" if uncertain else "certain",
                    "license": "CC-BY-4.0 (Synthetic Demo)",
                })
                idx += 1

    # Add 3 intentional exact duplicates for FR-01 testing
    for dup_i in range(3):
        src = records[dup_i]
        dup_id = f"img_{idx:04d}_dup.png"
        dup_path = img_dir / dup_id
        Image.open(src["file_path"]).save(dup_path)
        dup_rec = dict(src)
        dup_rec["image_id"] = dup_id
        dup_rec["file_path"] = str(dup_path)
        records.append(dup_rec)
        idx += 1

    df = pd.DataFrame(records)
    df.to_csv(output_dir / "raw_metadata.csv", index=False)
    return df


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent / "data"
    df = generate_dataset(base)
    print(f"Generated {len(df)} images in {base}")
