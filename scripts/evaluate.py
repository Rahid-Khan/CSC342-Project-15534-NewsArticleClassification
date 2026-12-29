"""Re-evaluate the saved models on the deterministic splits.

Usage: python -m scripts.evaluate --model all
Recreates the exact seed-42 splits, loads models/*.keras and prints
validation / internal-test / official-test metrics. Does not retrain
and does not overwrite results/metrics.json.
"""
import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

from src.config import MODEL_FILES, MODEL_LABELS
from src.data_loader import load_ag_news, prepare_splits
from src.evaluator import evaluate_predictions
from scripts.train import make_dataset, predict_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", "simple_rnn", "lstm"],
                        default="all")
    args = parser.parse_args()
    train_df, test_df, source = load_ag_news()
    splits, _ = prepare_splits(train_df, test_df)
    kinds = ["simple_rnn", "lstm"] if args.model == "all" else [args.model]
    for kind in kinds:
        model = tf.keras.models.load_model(MODEL_FILES[kind])
        for partition in ("validation", "internal_test", "official_test"):
            df = splits[partition]
            probs = predict_df(model, df)
            loss, _ = model.evaluate(make_dataset(df), verbose=0)
            m = evaluate_predictions(df["label"].to_numpy(), probs, loss)
            print(f"{MODEL_LABELS[kind]:11s} {partition:14s} "
                  f"accuracy={m['accuracy']*100:.2f}% "
                  f"macro_precision={m['macro_precision']*100:.2f}% "
                  f"macro_recall={m['macro_recall']*100:.2f}% "
                  f"macro_f1={m['macro_f1']*100:.2f}% loss={loss:.4f}")


if __name__ == "__main__":
    main()
