"""Verify submission completeness. Usage: python -m scripts.verify_project"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "app.py", "README.md", "requirements.txt", "Project_Report.pdf",
    "src/preprocessing.py", "src/architectures.py", "src/data_loader.py",
    "src/evaluator.py", "src/inference.py",
    "scripts/train.py", "scripts/evaluate.py", "scripts/generate_report.py",
    "models/simple_rnn.keras", "models/lstm.keras",
    "models/model_metadata.json",
    "results/metrics.json", "results/model_comparison.csv",
    "results/dataset_statistics.json", "results/predictions.csv",
    "results/figures/model_comparison.png",
    "results/figures/simple_rnn_confusion_matrix.png",
    "results/figures/lstm_confusion_matrix.png",
    "dataset/dataset_information.txt", "dataset/sample_articles.json",
    "notebooks/model_training.ipynb",
    "docs/viva_preparation.md", "docs/deployment_guide.md",
]


def main():
    missing = []
    for rel in REQUIRED:
        path = ROOT / rel
        ok = path.exists() and path.stat().st_size > 0
        print(f"{'OK  ' if ok else 'MISS'} {rel}")
        if not ok:
            missing.append(rel)
    metrics_path = ROOT / "results/metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        for kind in ("simple_rnn", "lstm"):
            acc = metrics[kind]["internal_test"]["accuracy"]
            print(f"{kind}: internal-test accuracy {acc*100:.2f}%")
        print(f"best_model (validation macro F1): {metrics['best_model']}")
    if missing:
        print(f"\nINCOMPLETE: {len(missing)} required item(s) missing.")
        sys.exit(1)
    print("\nAll required project items present.")


if __name__ == "__main__":
    main()
