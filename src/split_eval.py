"""
FR-03, FR-04 & Acceptance Tests (AT-01, AT-02, AT-03):
- Plant-level grouped split (no plant leakage across train/test).
- Separate lighting condition evaluation (domain shift).
- Per-class recall, confusion matrix, calibration (ECE), and abstention curve.
"""
from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import GroupShuffleSplit

from src.manifest import assess_image_quality
from src.models import (
    build_baseline_model,
    build_candidate_model,
    extract_baseline_features,
    extract_candidate_features,
    preprocess_image,
)

ABSTAIN_CONFIDENCE_THRESHOLD = 0.55


def compute_ece(y_true: np.ndarray, probs: np.ndarray, classes: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE)."""
    confidences = probs.max(axis=1)
    preds = classes[probs.argmax(axis=1)]
    accuracies = (preds == y_true).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if mask.any():
            ece += (mask.sum() / len(y_true)) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return round(float(ece), 4)


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: np.ndarray,
    conf_threshold: float = ABSTAIN_CONFIDENCE_THRESHOLD,
) -> dict:
    preds = classes[probs.argmax(axis=1)]
    confs = probs.max(axis=1)

    acc = float(accuracy_score(y_true, preds))
    recalls = recall_score(y_true, preds, labels=classes, average=None, zero_division=0)
    per_class_recall = {str(c): round(float(r), 4) for c, r in zip(classes, recalls)}
    cm = confusion_matrix(y_true, preds, labels=classes).tolist()
    ece = compute_ece(y_true, probs, classes)

    # Abstention metrics
    accepted = confs >= conf_threshold
    coverage = float(accepted.mean())
    abstained_rate = 1.0 - coverage
    acc_on_accepted = float(accuracy_score(y_true[accepted], preds[accepted])) if accepted.any() else 0.0

    # Abstention curve across thresholds
    curve = []
    for th in [0.40, 0.50, 0.55, 0.65, 0.75, 0.85]:
        m = confs >= th
        curve.append({
            "threshold": th,
            "coverage": round(float(m.mean()), 3),
            "accuracy": round(float(accuracy_score(y_true[m], preds[m])), 3) if m.any() else None,
        })

    return {
        "accuracy": round(acc, 4),
        "per_class_recall": per_class_recall,
        "confusion_matrix": cm,
        "ece": ece,
        "coverage_at_threshold": round(coverage, 4),
        "abstained_rate": round(abstained_rate, 4),
        "accuracy_on_accepted": round(acc_on_accepted, 4),
        "abstention_curve": curve,
    }


def run_training_and_evaluation(
    manifest_csv: str | Path,
    artifacts_dir: str | Path,
    holdout_lighting: str = "dim_cluttered",
    random_state: int = 42,
) -> dict:
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_csv)
    # Filter out exact duplicates for training/evaluation (FR-01)
    clean_df = df[~df["is_duplicate"]].copy().reset_index(drop=True)

    # FR-03: Separate lighting condition holdout + plant-level grouped split
    in_domain_df = clean_df[clean_df["lighting_group"] != holdout_lighting].reset_index(drop=True)
    shift_df = clean_df[clean_df["lighting_group"] == holdout_lighting].reset_index(drop=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=random_state)
    train_idx, test_idx = next(splitter.split(in_domain_df, in_domain_df["label"], groups=in_domain_df["plant_id"]))

    train_df = in_domain_df.iloc[train_idx].reset_index(drop=True)
    test_df = in_domain_df.iloc[test_idx].reset_index(drop=True)

    # AT-01 check: zero plant overlap between train and in-domain test
    overlap_plants = set(train_df["plant_id"]).intersection(set(test_df["plant_id"]))

    def _featurize(sub_df: pd.DataFrame):
        xb, xc = [], []
        for fp in sub_df["file_path"]:
            with Image.open(fp) as im:
                arr = preprocess_image(im)
            xb.append(extract_baseline_features(arr))
            xc.append(extract_candidate_features(arr))
        return np.vstack(xb), np.vstack(xc), sub_df["label"].to_numpy()

    Xb_train, Xc_train, y_train = _featurize(train_df)
    Xb_test, Xc_test, y_test = _featurize(test_df)
    Xb_shift, Xc_shift, y_shift = _featurize(shift_df)

    baseline = build_baseline_model(random_state=random_state)
    candidate = build_candidate_model(random_state=random_state)

    baseline.fit(Xb_train, y_train)
    candidate.fit(Xc_train, y_train)

    classes = candidate.classes_

    results = {
        "classes": classes.tolist(),
        "holdout_lighting": holdout_lighting,
        "split_summary": {
            "total_images": int(len(df)),
            "duplicates_removed": int(df["is_duplicate"].sum()),
            "train_images": int(len(train_df)),
            "in_domain_test_images": int(len(test_df)),
            "lighting_shift_test_images": int(len(shift_df)),
            "train_plants": int(train_df["plant_id"].nunique()),
            "test_plants": int(test_df["plant_id"].nunique()),
            "plant_overlap_count": int(len(overlap_plants)),
        },
        "in_domain": {
            "baseline": evaluate_predictions(y_test, baseline.predict_proba(Xb_test), classes),
            "candidate": evaluate_predictions(y_test, candidate.predict_proba(Xc_test), classes),
        },
        "lighting_shift": {
            "baseline": evaluate_predictions(y_shift, baseline.predict_proba(Xb_shift), classes),
            "candidate": evaluate_predictions(y_shift, candidate.predict_proba(Xc_shift), classes),
        },
        "by_device_shift": {},
    }

    # AT-03: Compare performance by capture_device on in-domain + shift
    eval_all_df = pd.concat([test_df, shift_df], ignore_index=True)
    Xb_all = np.vstack([Xb_test, Xb_shift])
    Xc_all = np.vstack([Xc_test, Xc_shift])
    y_all = np.concatenate([y_test, y_shift])
    cand_probs_all = candidate.predict_proba(Xc_all)
    base_probs_all = baseline.predict_proba(Xb_all)

    for dev in sorted(eval_all_df["capture_device"].unique()):
        m = (eval_all_df["capture_device"] == dev).to_numpy()
        results["by_device_shift"][dev] = {
            "count": int(m.sum()),
            "baseline_acc": round(float(accuracy_score(y_all[m], baseline.classes_[base_probs_all[m].argmax(axis=1)])), 4),
            "candidate_acc": round(float(accuracy_score(y_all[m], classes[cand_probs_all[m].argmax(axis=1)])), 4),
        }

    # Save models & results
    joblib.dump(baseline, artifacts_dir / "baseline_model.joblib")
    joblib.dump(candidate, artifacts_dir / "candidate_model.joblib")
    with open(artifacts_dir / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results
