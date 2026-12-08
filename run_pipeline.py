"""
End-to-end pipeline runner for LeafLens (ML-08) using PlantDoc (kagglehub).
Downloads PlantDoc (if not cached), builds the FR-01 manifest,
trains Baseline & Candidate models, and saves evaluation artifacts.
"""
from pathlib import Path
from src.load_plantdoc import load_plantdoc_dataset
from src.manifest import build_manifest
from src.split_eval import run_training_and_evaluation


def main():
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    artifacts_dir = root / "artifacts"

    print("Loading PlantDoc dataset via kagglehub...")
    load_plantdoc_dataset(data_dir, top_k_classes=4)

    raw_csv = data_dir / "raw_metadata.csv"
    manifest_csv = data_dir / "manifest.csv"
    print("Building image manifest (FR-01)...")
    manifest_df = build_manifest(raw_csv, manifest_csv)
    print(
        f"Manifest ready: {len(manifest_df)} rows | "
        f"Classes: {manifest_df['label'].nunique()} | "
        f"Duplicates: {manifest_df['is_duplicate'].sum()} | "
        f"Blurry: {manifest_df['is_blurry'].sum()} | "
        f"Dim: {manifest_df['is_dim'].sum()}"
    )

    print("Training models and evaluating domain shift (FR-02, FR-03, FR-04)...")
    results = run_training_and_evaluation(manifest_csv, artifacts_dir)
    print("In-Domain Accuracy  -> Baseline:", results["in_domain"]["baseline"]["accuracy"],
          "| Candidate:", results["in_domain"]["candidate"]["accuracy"])
    print("Lighting Shift Acc  -> Baseline:", results["lighting_shift"]["baseline"]["accuracy"],
          "| Candidate:", results["lighting_shift"]["candidate"]["accuracy"])
    print("Artifacts saved to:", artifacts_dir)


if __name__ == "__main__":
    main()
