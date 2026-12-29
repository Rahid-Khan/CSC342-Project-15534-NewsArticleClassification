"""Train Simple RNN and LSTM on AG News and evaluate them.

Usage (from repository root):
    python -m scripts.train --mode smoke --model all   # quick pipeline check
    python -m scripts.train --mode full  --model all   # final academic run

Smoke artifacts are written to models/smoke/ and results/smoke/ and are
never reported as final results. Full artifacts go to models/ and results/.
Model selection uses validation macro F1 only; both test sets are
evaluated once, after selection, with frozen checkpoints.
"""
import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from src.architectures import architecture_summary, build_model, build_vectorizer
from src.config import (BATCH_SIZE, CLASS_COLORS, CLASS_NAMES, DENSE_UNITS,
                        DROPOUT, EMBEDDING_DIM, FIGURES_DIR, LEARNING_RATE,
                        MAX_EPOCHS, MAX_TOKENS, MODEL_LABELS, MODELS_DIR,
                        RECURRENT_UNITS, RESULTS_DIR, SEED, SEQUENCE_LENGTH)
from src.data_loader import load_ag_news, prepare_splits
from src.evaluator import evaluate_predictions

STOP = set("the a an and or of to in on for with as at by from is are was were "
           "be been it its this that he she they we you i his her their our "
           "s t will would can could has have had not but".split())


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    print(f"  saved {path}")


def dataset_statistics(splits, split_stats, source):
    train = splits["train"]
    lengths = np.array([len(t.split()) for t in train["text"]])
    vocab = Counter()
    top_words = {}
    for idx, name in enumerate(CLASS_NAMES):
        counter = Counter()
        for text in train.loc[train["label"] == idx, "text"]:
            words = [w for w in re.findall(r"[a-z']+", text.lower())
                     if len(w) > 2 and w not in STOP]
            counter.update(words)
            vocab.update(words)
        top_words[name] = counter.most_common(12)
    stats = {
        "source": source,
        "original_records": 127600,
        "official_train_records": 120000,
        "official_test_records": 7600,
        "classes": CLASS_NAMES,
        **split_stats,
        "train_word_length": {
            "mean": float(lengths.mean()), "median": float(np.median(lengths)),
            "min": int(lengths.min()), "max": int(lengths.max()),
            "p90": float(np.percentile(lengths, 90)),
            "p95": float(np.percentile(lengths, 95)),
            "p99": float(np.percentile(lengths, 99)),
            "truncated_at_sequence_length_pct":
                float((lengths > SEQUENCE_LENGTH).mean() * 100),
        },
        "train_unique_words_filtered": int(len(vocab)),
        "top_words_by_class": {k: [[w, int(c)] for w, c in v]
                               for k, v in top_words.items()},
    }
    return stats


def dataset_figures(splits, figures_dir):
    figures_dir.mkdir(parents=True, exist_ok=True)
    counts = [int((splits["official_test"]["label"] == i).sum() +
                  (splits["train"]["label"] == i).sum() +
                  (splits["validation"]["label"] == i).sum() +
                  (splits["internal_test"]["label"] == i).sum())
              for i in range(4)]
    # Original distribution is exactly balanced; plot prepared pool + official.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(CLASS_NAMES, counts, color=CLASS_COLORS)
    ax.set_ylabel("Articles (prepared pool + official test)")
    ax.set_title("AG News class distribution after deduplication")
    for i, c in enumerate(counts):
        ax.text(i, c + 400, f"{c:,}", ha="center", fontsize=9)
    plt.xticks(rotation=12, ha="right"); plt.tight_layout()
    fig.savefig(figures_dir / "class_distribution.png", dpi=200); plt.close(fig)

    lengths = [len(t.split()) for t in splits["train"]["text"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(lengths, bins=50, color="#0F766E", edgecolor="white")
    ax.axvline(SEQUENCE_LENGTH, color="#DC2626", linestyle="--",
               label=f"Sequence length = {SEQUENCE_LENGTH}")
    ax.set_xlabel("Words per article (title + description)")
    ax.set_ylabel("Training articles")
    ax.set_title("Article length distribution (training partition)")
    ax.legend(); plt.tight_layout()
    fig.savefig(figures_dir / "article_length_distribution.png", dpi=200)
    plt.close(fig)


def training_figures(kind, history, figures_dir):
    label = MODEL_LABELS[kind]
    for metric, title in (("accuracy", "Accuracy"), ("loss", "Loss")):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(history[metric], marker="o", label=f"Training {metric}")
        ax.plot(history[f"val_{metric}"], marker="s", label=f"Validation {metric}")
        ax.set_xlabel("Epoch"); ax.set_ylabel(title)
        ax.set_title(f"{label}: training vs validation {metric}")
        ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
        fig.savefig(figures_dir / f"{kind}_{metric}.png", dpi=200); plt.close(fig)


def confusion_figure(kind, cm, figures_dir, partition="internal_test"):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4), [c.replace(" & ", " &\n") for c in CLASS_NAMES])
    ax.set_yticks(range(4), CLASS_NAMES)
    ax.set_xlabel("Predicted category"); ax.set_ylabel("Actual category")
    ax.set_title(f"{MODEL_LABELS[kind]} confusion matrix\n({partition.replace('_', ' ')})")
    thresh = cm.max() / 2
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=10)
    fig.colorbar(im, ax=ax); plt.tight_layout()
    fig.savefig(figures_dir / f"{kind}_confusion_matrix.png", dpi=200)
    plt.close(fig)


def comparison_figures(metrics, figures_dir):
    kinds = ["simple_rnn", "lstm"]
    labels = [MODEL_LABELS[k] for k in kinds]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, partition, title in (
            (axes[0], "internal_test", "Internal test (15% split)"),
            (axes[1], "official_test", "Official AG News test (7,600)")):
        vals = [metrics[k][partition]["accuracy"] * 100 for k in kinds]
        f1s = [metrics[k][partition]["macro_f1"] * 100 for k in kinds]
        x = np.arange(2)
        ax.bar(x - 0.2, vals, 0.4, label="Accuracy %", color="#0F766E")
        ax.bar(x + 0.2, f1s, 0.4, label="Macro F1 %", color="#2563EB")
        ax.set_xticks(x, labels); ax.set_ylim(0, 100); ax.set_title(title)
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        for i, (a, f) in enumerate(zip(vals, f1s)):
            ax.text(i - 0.2, a + 1, f"{a:.2f}", ha="center", fontsize=9)
            ax.text(i + 0.2, f + 1, f"{f:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=200); plt.close(fig)


def make_dataset(df, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices(
        (df["text"].to_numpy(dtype=object).reshape(-1, 1),
         df["label"].to_numpy(dtype=np.int64)))
    if shuffle:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def predict_df(model, df):
    return model.predict(make_dataset(df), verbose=0)


def measure_latency(model, sample_text):
    x = tf.constant([[sample_text]])
    for _ in range(3):
        model.predict(x, verbose=0)
    times = []
    for _ in range(30):
        start = time.perf_counter()
        model.predict(x, verbose=0)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def strip_optimizer_state(model_path):
    """Remove Adam optimizer variables from a saved .keras file.

    Inference does not need them; this cuts each model file from
    ~47 MB to ~15 MB for GitHub / Streamlit Cloud. Predictions are
    unchanged (verified in tests/test_models.py)."""
    import io
    import zipfile

    import h5py

    model_path = Path(model_path)
    zin = zipfile.ZipFile(model_path)
    src = h5py.File(io.BytesIO(zin.read("model.weights.h5")), "r")
    buf = io.BytesIO()
    dst = h5py.File(buf, "w")
    for k, v in src.attrs.items():
        dst.attrs[k] = v

    def copy(name, obj):
        if name.startswith("optimizer"):
            return
        if isinstance(obj, h5py.Dataset):
            d = dst.create_dataset(name, data=obj[()])
            for k, v in obj.attrs.items():
                d.attrs[k] = v
        if name in dst:
            for k, v in obj.attrs.items():
                dst[name].attrs[k] = v

    src.visititems(copy)
    dst.close(); src.close()
    tmp = model_path.with_suffix(".stripped.keras")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            zout.writestr(item.filename,
                          buf.getvalue() if item.filename == "model.weights.h5"
                          else zin.read(item.filename))
    zin.close()
    tmp.replace(model_path)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--model", choices=["all", "simple_rnn", "lstm"],
                        default="all")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    models_dir = MODELS_DIR / "smoke" if smoke else MODELS_DIR
    results_dir = RESULTS_DIR / "smoke" if smoke else RESULTS_DIR
    figures_dir = results_dir / "figures"
    for d in (models_dir, results_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)
    max_epochs = args.epochs or (2 if smoke else MAX_EPOCHS)

    print("[1/6] Loading AG News ...")
    train_df, test_df, source = load_ag_news()
    print(f"  source: {source}; train={len(train_df):,} test={len(test_df):,}")
    splits, split_stats = prepare_splits(train_df, test_df)
    print(f"  splits: {split_stats['split_records']}")
    if smoke:
        splits = {k: v.groupby("label", group_keys=False).head(1000)
                  if k == "train" else
                  v.groupby("label", group_keys=False).head(250)
                  for k, v in splits.items()}
        print("  SMOKE MODE: small subsets, artifacts isolated, not final results")

    print("[2/6] Dataset statistics and figures ...")
    stats = dataset_statistics(splits, split_stats, source)
    save_json(stats, results_dir / "dataset_statistics.json")
    if not smoke:
        dataset_figures(splits, figures_dir)
        samples = []
        for idx, name in enumerate(CLASS_NAMES):
            rows = splits["official_test"][splits["official_test"]["label"] == idx].head(2)
            for _, row in rows.iterrows():
                samples.append({"category": name, "title": str(row["title"]),
                                "description": str(row["description"])})
        save_json(samples, Path("dataset/sample_articles.json"))

    print("[3/6] Adapting vocabulary on training text only ...")
    keras.utils.set_random_seed(SEED)
    vectorizer = build_vectorizer(splits["train"]["text"].tolist())
    vocab = vectorizer.get_vocabulary()
    print(f"  vocabulary size: {len(vocab):,} (cap {MAX_TOKENS:,})")

    kinds = ["simple_rnn", "lstm"] if args.model == "all" else [args.model]
    metrics, histories, trained = {}, {}, {}
    for kind in kinds:
        print(f"[4/6] Training {MODEL_LABELS[kind]} (max {max_epochs} epochs) ...")
        keras.utils.set_random_seed(SEED)
        model = build_model(kind, vectorizer)
        model.summary(print_fn=lambda s: print("   " + s))
        checkpoint = models_dir / f"{kind}.keras"
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", mode="max", patience=4,
                restore_best_weights=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2,
                min_lr=1e-5, verbose=1),
            keras.callbacks.ModelCheckpoint(
                str(checkpoint), monitor="val_accuracy", mode="max",
                save_best_only=True, verbose=1),
        ]
        start = time.perf_counter()
        history = model.fit(
            make_dataset(splits["train"], shuffle=True),
            validation_data=make_dataset(splits["validation"]),
            epochs=max_epochs, callbacks=callbacks, verbose=2)
        duration = time.perf_counter() - start
        # Reload the best checkpoint so evaluation uses frozen best weights,
        # then strip optimizer state for a deployable file size.
        strip_optimizer_state(checkpoint)
        model = keras.models.load_model(checkpoint)
        trained[kind] = model
        hist = {k: [float(v) for v in vals]
                for k, vals in history.history.items()}
        hist["epochs_run"] = len(hist["loss"])
        hist["best_epoch"] = int(np.argmax(hist["val_accuracy"])) + 1
        hist["training_duration_seconds"] = float(duration)
        histories[kind] = hist
        save_json(hist, results_dir / f"{kind}_history.json")
        training_figures(kind, hist, figures_dir)
        print(f"  {MODEL_LABELS[kind]} done in {duration/60:.1f} min, "
              f"best epoch {hist['best_epoch']}")

    print("[5/6] Evaluating frozen checkpoints (validation, internal test, "
          "official test) ...")
    error_examples = {}
    for kind in kinds:
        model = trained[kind]
        metrics[kind] = {}
        for partition in ("validation", "internal_test", "official_test"):
            df = splits[partition]
            probs = predict_df(model, df)
            loss, _ = model.evaluate(make_dataset(df), verbose=0)
            result = evaluate_predictions(df["label"].to_numpy(), probs, loss)
            metrics[kind][partition] = result
            print(f"  {MODEL_LABELS[kind]:11s} {partition:14s} "
                  f"acc={result['accuracy']*100:.2f}%  "
                  f"macroF1={result['macro_f1']*100:.2f}%  loss={loss:.4f}")
            if partition == "internal_test":
                confusion_figure(kind, result["confusion_matrix"], figures_dir)
                pred = probs.argmax(axis=1)
                wrong = np.where(pred != df["label"].to_numpy())[0]
                order = wrong[np.argsort(-probs[wrong].max(axis=1))][:12]
                error_examples[kind] = [{
                    "text": str(df["text"].iloc[i])[:400],
                    "actual": CLASS_NAMES[int(df["label"].iloc[i])],
                    "predicted": CLASS_NAMES[int(pred[i])],
                    "confidence": float(probs[i].max()),
                } for i in order]
        metrics[kind]["parameters"] = int(model.count_params())
        metrics[kind]["model_file_bytes"] = int(
            (models_dir / f"{kind}.keras").stat().st_size)
        metrics[kind]["training_duration_seconds"] = \
            histories[kind]["training_duration_seconds"]
        metrics[kind]["epochs_run"] = histories[kind]["epochs_run"]
        metrics[kind]["best_epoch"] = \
            histories[kind]["best_epoch"]
        metrics[kind]["inference_latency_ms_median"] = measure_latency(
            model, str(splits["validation"]["text"].iloc[0]))
        metrics[kind]["architecture"] = architecture_summary(model)

    if len(kinds) == 2:
        # Selection rule fixed BEFORE test evaluation: best validation
        # macro F1, validation loss as tie-breaker.
        best = max(kinds, key=lambda k: (
            metrics[k]["validation"]["macro_f1"],
            -metrics[k]["validation"]["loss"]))
    else:
        best = kinds[0]
    print(f"  Selected deployment model (validation macro F1): "
          f"{MODEL_LABELS[best]}")
    metrics["best_model"] = best
    metrics["selection_rule"] = ("Highest validation macro F1; "
                                 "validation loss as tie-breaker. "
                                 "Test sets not used for selection.")
    save_json(metrics, results_dir / "metrics.json")
    save_json(error_examples, results_dir / "error_examples.json")
    if len(kinds) == 2:
        comparison_figures(metrics, figures_dir)
        rows = []
        for kind in kinds:
            row = {"model": MODEL_LABELS[kind]}
            for partition in ("validation", "internal_test", "official_test"):
                m = metrics[kind][partition]
                row[f"{partition}_accuracy"] = m["accuracy"]
                row[f"{partition}_macro_precision"] = m["macro_precision"]
                row[f"{partition}_macro_recall"] = m["macro_recall"]
                row[f"{partition}_macro_f1"] = m["macro_f1"]
                row[f"{partition}_loss"] = m["loss"]
            row.update({
                "parameters": metrics[kind]["parameters"],
                "training_duration_seconds": metrics[kind]["training_duration_seconds"],
                "epochs_run": metrics[kind]["epochs_run"],
                "best_epoch": metrics[kind]["best_epoch"],
                "inference_latency_ms_median": metrics[kind]["inference_latency_ms_median"],
                "model_file_bytes": metrics[kind]["model_file_bytes"],
            })
            rows.append(row)
        pd.DataFrame(rows).to_csv(results_dir / "model_comparison.csv", index=False)
        print(f"  saved {results_dir / 'model_comparison.csv'}")

        # Internal-test predictions of the selected model.
        df = splits["internal_test"]
        probs = predict_df(trained[best], df)
        pd.DataFrame({
            "text": df["text"].str.slice(0, 300).to_numpy(),
            "actual": [CLASS_NAMES[i] for i in df["label"]],
            "predicted": [CLASS_NAMES[i] for i in probs.argmax(axis=1)],
            "confidence": probs.max(axis=1),
        }).to_csv(results_dir / "predictions.csv", index=False)
        print(f"  saved {results_dir / 'predictions.csv'}")

    print("[6/6] Saving model metadata ...")
    metadata = {
        "app": "NewsLens AI", "project_id": "TXT-02",
        "student": "Abdul Sami", "registration": "15534",
        "best_model": best, "class_names": CLASS_NAMES,
        "config": {
            "max_tokens": MAX_TOKENS, "sequence_length": SEQUENCE_LENGTH,
            "embedding_dim": EMBEDDING_DIM, "recurrent_units": RECURRENT_UNITS,
            "dense_units": DENSE_UNITS, "dropout": DROPOUT,
            "batch_size": BATCH_SIZE, "max_epochs": max_epochs,
            "learning_rate": LEARNING_RATE, "optimizer": "Adam",
            "loss": "sparse_categorical_crossentropy", "seed": SEED,
            "vocabulary_size_actual": len(vocab),
        },
        "split_records": split_stats["split_records"],
        "mode": args.mode,
    }
    save_json(metadata, models_dir / "model_metadata.json")
    print("DONE.")


if __name__ == "__main__":
    main()
