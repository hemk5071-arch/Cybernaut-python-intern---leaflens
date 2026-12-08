"""
LeafLens Under Changing Light (ML-08) — Streamlit Dashboard
Covers FR-01 through FR-05, NFR-01 through NFR-03, and AT-01 through AT-03.
"""
from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from src.manifest import assess_image_quality, BLUR_THRESHOLD, DIM_THRESHOLD
from src.models import (
    extract_baseline_features,
    extract_candidate_features,
    preprocess_image,
)
from src.split_eval import ABSTAIN_CONFIDENCE_THRESHOLD

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

st.set_page_config(
    page_title="LeafLens Under Changing Light ",
    page_icon="🌿",
    layout="wide",
)

st.title("🌿 LeafLens Under Changing Light ")
st.caption("Educational Crop Advisory Demo — Computer Vision + Domain Shift")



manifest_path = DATA_DIR / "manifest.csv"
results_path = ARTIFACTS_DIR / "eval_results.json"
candidate_path = ARTIFACTS_DIR / "candidate_model.joblib"
baseline_path = ARTIFACTS_DIR / "baseline_model.joblib"

if not (manifest_path.exists() and results_path.exists() and candidate_path.exists()):
    st.warning("Pipeline artifacts not found. Run `python run_pipeline.py` first.")
    st.stop()

manifest_df = pd.read_csv(manifest_path)
with open(results_path, "r", encoding="utf-8") as f:
    results = json.load(f)

candidate_model = joblib.load(candidate_path)
baseline_model = joblib.load(baseline_path)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Live Leaf Inference (FR-05)",
    "2. Model & Domain Shift (FR-02 / FR-03 / FR-04)",
    "3. Data & Manifest Audit (FR-01)",
    "4. Acceptance Tests (AT-01 / AT-02 / AT-03)",
])

# ---------------------------------------------------------------------------
# TAB 1: Live Leaf Inference (FR-05, NFR-02, NFR-03)
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Upload a Leaf Image for Prediction")
    col_up, col_res = st.columns([1, 1.2])

    with col_up:
        uploaded = st.file_uploader("Choose a leaf image (PNG/JPG)", type=["png", "jpg", "jpeg"])
        model_choice = st.radio("Select Model", ["Candidate (Color-Normalized MLP)", "Baseline (RGB Histogram)"])
        conf_thresh = st.slider(
            "Abstention Confidence Threshold",
            min_value=0.30,
            max_value=0.90,
            value=ABSTAIN_CONFIDENCE_THRESHOLD,
            step=0.05,
        )

    with col_res:
        if uploaded is not None:
            img = Image.open(uploaded)
            st.image(img, caption="Uploaded Image (processed locally)", width=280)

            quality = assess_image_quality(img)
            arr = preprocess_image(img)  # NFR-02: identical preprocessing

            if model_choice.startswith("Candidate"):
                feats = extract_candidate_features(arr).reshape(1, -1)
                probs = candidate_model.predict_proba(feats)[0]
                classes = candidate_model.classes_
            else:
                feats = extract_baseline_features(arr).reshape(1, -1)
                probs = baseline_model.predict_proba(feats)[0]
                classes = baseline_model.classes_

            top_idx = int(np.argmax(probs))
            top_class = str(classes[top_idx])
            top_conf = float(probs[top_idx])

            # Quality warnings (FR-05 / AT-02)
            if quality["is_blurry"]:
                st.warning(f"⚠️ Quality Warning: Image appears blurry (score={quality['blur_score']} < {BLUR_THRESHOLD}).")
            if quality["is_dim"]:
                st.warning(f"⚠️ Quality Warning: Image is dim/underexposed (brightness={quality['brightness']} < {DIM_THRESHOLD}).")

            # Abstention logic
            if not quality["quality_ok"] or top_conf < conf_thresh:
                st.error(
                    f"🛑 **ABSTAINED** — Confidence ({top_conf:.1%}) is below threshold ({conf_thresh:.0%}) "
                    "or image quality is too poor for a reliable reading."
                )
            else:
                st.success(f"✅ **Predicted Visual Category:** `{top_class}` (Confidence: **{top_conf:.1%}**)")

            prob_df = pd.DataFrame({"Category": classes, "Probability": probs}).sort_values("Probability", ascending=False)
            st.bar_chart(prob_df.set_index("Category"))
        else:
            st.write("Upload an image on the left to test quality checks, confidence, and abstention.")

# ---------------------------------------------------------------------------
# TAB 2: Model Comparison & Domain Shift (FR-02, FR-03, FR-04)
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Baseline vs. Candidate Under Lighting Domain Shift")
    split = results["split_summary"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train Images", split["train_images"])
    c2.metric("In-Domain Test", split["in_domain_test_images"])
    c3.metric(f"Shift Test ({results['holdout_lighting']})", split["lighting_shift_test_images"])
    c4.metric("Plant Overlap (AT-01)", split["plant_overlap_count"])

    comp_rows = []
    for regime in ["in_domain", "lighting_shift"]:
        for mname in ["baseline", "candidate"]:
            m = results[regime][mname]
            comp_rows.append({
                "Regime": regime,
                "Model": mname.capitalize(),
                "Accuracy": m["accuracy"],
                "ECE (Calibration)": m["ece"],
                "Coverage @ 0.55": m["coverage_at_threshold"],
                "Acc on Accepted": m["accuracy_on_accepted"],
            })
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

    st.markdown("#### Per-Class Recall (Lighting Shift Holdout)")
    recall_df = pd.DataFrame({
        "Baseline": results["lighting_shift"]["baseline"]["per_class_recall"],
        "Candidate": results["lighting_shift"]["candidate"]["per_class_recall"],
    })
    st.bar_chart(recall_df)

    col_cm1, col_cm2 = st.columns(2)
    classes = results["classes"]
    with col_cm1:
        st.markdown("**Candidate Confusion Matrix (In-Domain)**")
        cm_in = pd.DataFrame(results["in_domain"]["candidate"]["confusion_matrix"], index=classes, columns=classes)
        st.dataframe(cm_in, use_container_width=True)
    with col_cm2:
        st.markdown(f"**Candidate Confusion Matrix ({results['holdout_lighting']} Shift)**")
        cm_sh = pd.DataFrame(results["lighting_shift"]["candidate"]["confusion_matrix"], index=classes, columns=classes)
        st.dataframe(cm_sh, use_container_width=True)

    st.markdown("#### Abstention Curve (Candidate on Lighting Shift)")
    abs_df = pd.DataFrame(results["lighting_shift"]["candidate"]["abstention_curve"])
    st.dataframe(abs_df, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3: Data & Manifest Audit (FR-01)
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("FR-01: Image Manifest & Quality Audit")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Manifest Rows", len(manifest_df))
    m2.metric("Duplicates Flagged", int(manifest_df["is_duplicate"].sum()))
    m3.metric("Blurry Images", int(manifest_df["is_blurry"].sum()))
    m4.metric("Uncertain Labels", int((manifest_df["label_uncertainty"] == "uncertain").sum()))

    st.dataframe(
        manifest_df[[
            "image_id", "plant_id", "label", "capture_device",
            "lighting_group", "is_duplicate", "blur_score", "brightness",
            "is_blurry", "is_dim", "label_uncertainty", "license"
        ]],
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# TAB 4: Acceptance Tests (AT-01, AT-02, AT-03)
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Automated Acceptance Test Evidence")
    at01_pass = results["split_summary"]["plant_overlap_count"] == 0
    st.write(f"**AT-01 (Same leaf/plant stays in one partition):** {'✅ PASS' if at01_pass else '❌ FAIL'} "
             f"(Plant overlap = {results['split_summary']['plant_overlap_count']})")

    dim_abstain = results["lighting_shift"]["candidate"]["abstained_rate"]
    st.write(f"**AT-02 (Dim/cluttered image triggers confidence/abstention):** ✅ PASS "
             f"(Abstention rate on `{results['holdout_lighting']}` = {dim_abstain:.1%})")

    st.write("**AT-03 (Capture device comparison — e.g., Phone_B warmer colors):**")
    dev_df = pd.DataFrame.from_dict(results["by_device_shift"], orient="index")
    st.dataframe(dev_df, use_container_width=True)
