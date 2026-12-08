"""
FR-02 & NFR-02: Preprocessing, Baseline Model, and Candidate Model.
- NFR-02: Identical preprocessing for training and inference.
- Baseline: Simple color-histogram + edge-summary LogisticRegression.
- Candidate: Multi-scale spatial + color-normalized + texture MLPClassifier
  (or MobileNetV2 transfer learning if PyTorch/torchvision is available).
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

IMAGE_SIZE = (224, 224)


def preprocess_image(img: Image.Image) -> np.ndarray:
    """
    NFR-02: Identical preprocessing used in both training and inference.
    Converts to RGB, resizes to 224x224, returns float32 array in [0, 1].
    """
    rgb = img.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(rgb, dtype=np.float32) / 255.0


def extract_baseline_features(arr: np.ndarray) -> np.ndarray:
    """Simple image-feature baseline: 16-bin RGB histograms + channel means/stds."""
    feats = []
    for c in range(3):
        hist, _ = np.histogram(arr[:, :, c], bins=16, range=(0.0, 1.0), density=True)
        feats.append(hist)
        feats.append(np.array([arr[:, :, c].mean(), arr[:, :, c].std()], dtype=np.float32))
    return np.concatenate(feats).astype(np.float32)


def extract_candidate_features(arr: np.ndarray) -> np.ndarray:
    """
    Rich domain-shift-resilient features:
    - Per-image gray-world white-balance normalization (mitigates warm/cool device shifts)
    - Center crop vs full image color statistics (separates leaf from background clutter)
    - Gradient magnitude histogram (captures spots & mildew texture)
    """
    # Gray-world illumination normalization
    ch_means = arr.mean(axis=(0, 1), keepdims=True) + 1e-6
    norm_arr = np.clip(arr * (ch_means.mean() / ch_means), 0.0, 1.0)

    # Center crop (leaf region) vs border
    h, w, _ = norm_arr.shape
    center = norm_arr[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5]

    feats = []
    for region in (norm_arr, center):
        for c in range(3):
            hist, _ = np.histogram(region[:, :, c], bins=16, range=(0.0, 1.0), density=True)
            feats.append(hist)
            feats.append(np.array([region[:, :, c].mean(), region[:, :, c].std()], dtype=np.float32))

    # Green-Red and Green-Blue normalized difference indices (chlorophyll / yellowing)
    r, g, b = center[:, :, 0], center[:, :, 1], center[:, :, 2]
    gr_diff = (g - r) / (g + r + 1e-5)
    gb_diff = (g - b) / (g + b + 1e-5)
    feats.append(np.array([gr_diff.mean(), gr_diff.std(), gb_diff.mean(), gb_diff.std()], dtype=np.float32))

    # Texture / edge energy in center
    gray = center.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_hist, _ = np.histogram(gx, bins=8, range=(0.0, 0.5), density=True)
    feats.append(edge_hist)
    feats.append(np.array([gx.mean(), gx.std(), gy.mean(), gy.std()], dtype=np.float32))

    return np.concatenate(feats).astype(np.float32)


def build_baseline_model(random_state: int = 42) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
    ])


def build_candidate_model(random_state: int = 42) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            alpha=1e-2,
            max_iter=400,
            early_stopping=False,
            random_state=random_state,
        )),
    ])
