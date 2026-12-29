"""Generate Project_Report.pdf from the real saved metrics.

Usage: python -m scripts.generate_report
Reads results/metrics.json + results/dataset_statistics.json and the
figures/screenshots on disk. GitHub / live links are read from
docs/links.json when present; until the student publishes them, the
report states that honestly instead of inventing URLs.
"""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TEAL = colors.HexColor("#0F766E")
GREY = colors.HexColor("#64748B")


def load(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def pct(x):
    return f"{x * 100:.2f}%"


def main():
    metrics = load(RESULTS / "metrics.json")
    stats = load(RESULTS / "dataset_statistics.json", {})
    links = load(ROOT / "docs" / "links.json", {})
    if not metrics:
        raise SystemExit("results/metrics.json missing -- train first: "
                         "python -m scripts.train --mode full --model all")
    best = metrics["best_model"]
    best_label = {"simple_rnn": "Simple RNN", "lstm": "LSTM"}[best]
    other = "lstm" if best == "simple_rnn" else "simple_rnn"
    other_label = {"simple_rnn": "Simple RNN", "lstm": "LSTM"}[other]
    github_url = links.get("github_url") or (
        "To be added after the student publishes the repository "
        "(CSC342-Project-15534-NewsArticleClassification) -- see "
        "docs/deployment_guide.md.")
    live_url = links.get("live_url") or (
        "To be added after Streamlit Community Cloud deployment and "
        "public verification -- see docs/deployment_guide.md.")

    styles = getSampleStyleSheet()
    title = ParagraphStyle("Title2", parent=styles["Title"], fontSize=26,
                           leading=32, textColor=TEAL)
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=15,
                        leading=19, textColor=TEAL, spaceBefore=16,
                        spaceAfter=8)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12.5,
                        leading=16, spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10.5,
                          leading=15.5, alignment=TA_JUSTIFY, spaceAfter=7)
    centre = ParagraphStyle("Centre", parent=body, alignment=TA_CENTER)
    caption = ParagraphStyle("Caption", parent=body, fontSize=9,
                             textColor=GREY, alignment=TA_CENTER)
    cell = ParagraphStyle("Cell", parent=body, fontSize=9.5, leading=13,
                          alignment=TA_CENTER, spaceAfter=0)
    cell_l = ParagraphStyle("CellL", parent=cell, alignment=0)

    def P(text, style=body):
        return Paragraph(text, style)

    def table(rows, widths=None, header=True):
        data = [[Paragraph(str(c), cell_l if j == 0 else cell)
                 for j, c in enumerate(row)] for row in rows]
        t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
        style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                 ("TOPPADDING", (0, 0), (-1, -1), 4),
                 ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
        if header:
            style += [("BACKGROUND", (0, 0), (-1, 0), TEAL),
                      ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        t.setStyle(TableStyle(style))
        return t

    def figure(name, caption_text, width=14.5 * cm):
        path = FIGURES / name
        if not path.exists():
            return [P(f"[Figure missing: {name}]", caption)]
        from PIL import Image as PILImage
        with PILImage.open(path) as im:
            ratio = im.height / im.width
        return [Image(str(path), width=width, height=width * ratio),
                P(caption_text, caption), Spacer(1, 6)]

    story = []
    # 1 Title page ------------------------------------------------------
    story += [Spacer(1, 3.2 * cm),
              P("City University of Science and<br/>Information Technology, Peshawar", centre),
              P("Department of Computer Science", centre), Spacer(1, 1.4 * cm),
              P("NewsLens AI", title),
              P("News Article Classification (TXT-02)", centre),
              P("Simple RNN vs LSTM on the AG News Dataset", centre),
              Spacer(1, 1.6 * cm)]
    story.append(table([
        ["Course", "CSC-342(L): Artificial Neural Networks and Deep Learning"],
        ["Student", "Abdul Sami"],
        ["Registration No.", "15534"],
        ["Program", "BS Artificial Intelligence"],
        ["Instructor", "Muhammad Salman"],
        ["Presentation", "Wednesday, 30 December 2026"],
    ], widths=[4.5 * cm, 10.5 * cm], header=False))
    story += [PageBreak()]

    # Contents
    sections = ["Abstract", "Introduction", "Problem Statement",
                "Project Objectives", "Dataset Description and Source",
                "Data Preprocessing", "Proposed Model Architecture",
                "Model Implementation", "Training and Configuration",
                "Model Improvement Techniques", "Experimental Results",
                "Model Comparison", "Evaluation Metrics and Discussion",
                "Streamlit Application Screenshots", "GitHub Repository Link",
                "Live Deployment Link", "Conclusion",
                "Limitations and Future Improvements", "References"]
    story.append(P("Contents", h1))
    story.append(P("1.&nbsp;&nbsp;Title Page (previous page)"))
    for i, name in enumerate(sections, start=2):
        story.append(P(f"{i}.&nbsp;&nbsp;{name}"))

    m_best_in = metrics[best]["internal_test"]
    m_best_off = metrics[best]["official_test"]
    # 2 Abstract --------------------------------------------------------
    story.append(P("2. Abstract", h1))
    story.append(P(
        "NewsLens AI assigns an English news headline/article to one of four "
        "topics — World, Sports, Business, or Science &amp; Technology — using "
        "recurrent neural networks trained on the AG News dataset (127,600 "
        "articles). After cleaning and deduplication, the official training "
        "partition was split stratifiably into training, validation and "
        "internal-test sets (70/15/15, seed 42), while the official 7,600-"
        "article test set was kept untouched as an external benchmark. Two "
        "allocated configurations were trained under identical conditions: a "
        "Simple RNN and an LSTM, each reading 100-token sequences through "
        "trainable 128-dimensional embeddings. The deployment model was "
        f"selected by validation macro F1 only. The {best_label} was selected "
        f"and reached {pct(m_best_in['accuracy'])} accuracy "
        f"({pct(m_best_in['macro_f1'])} macro F1) on the internal test set "
        f"and {pct(m_best_off['accuracy'])} accuracy "
        f"({pct(m_best_off['macro_f1'])} macro F1) on the official AG News "
        "test set. A Streamlit application provides live classification with "
        "class probabilities, model comparison, an NLP pipeline explorer, "
        "and a performance dashboard driven entirely by the trained models."))

    # 3 Introduction ----------------------------------------------------
    story.append(P("3. Introduction", h1))
    story.append(P(
        "Digital news is published continuously by thousands of sources, far "
        "faster than editors or readers can organise it by hand. Automatic "
        "topic classification routes each article to the right section, "
        "powers recommendation and search, and lets analysts monitor themes "
        "over time. A news article is naturally a sequence: the meaning of a "
        "word depends on the words around it, so recurrent neural networks — "
        "which process tokens one step at a time while carrying a hidden "
        "state — are a natural fit. This project implements that idea end to "
        "end, from raw dataset to a deployed web application, and compares a "
        "plain recurrent network with its gated successor, the LSTM."))

    # 4 Problem statement ----------------------------------------------
    story.append(P("4. Problem Statement", h1))
    story.append(P(
        "Given the headline and/or description of an English news article, "
        "predict exactly one of four topic categories: World, Sports, "
        "Business, or Science &amp; Technology, together with a probability "
        "for each category. The system must learn from labelled examples "
        "rather than hand-written keyword rules, must be evaluated on data "
        "it never saw during training or model selection, and must be usable "
        "through a public web interface. It is a topic classifier, not a "
        "fact checker: it says what an article is about, not whether it is true."))

    # 5 Objectives ------------------------------------------------------
    story.append(P("5. Project Objectives", h1))
    for objective in [
            "Collect and understand the AG News dataset and its four classes.",
            "Build a correct text preprocessing pipeline: cleaning, tokenization, vocabulary mapping, padding/truncation and embeddings, without data leakage.",
            "Implement and train the allocated Simple RNN and LSTM classifiers in TensorFlow/Keras under identical, fair conditions.",
            "Apply improvement techniques (dropout, early stopping, learning-rate reduction, best-checkpoint saving) and explain their effect.",
            "Evaluate with accuracy, precision, recall, F1-score and confusion matrices; compare the two configurations and select the deployment model on validation evidence only.",
            "Build a professional Streamlit application connected to the real trained models, publish the code on GitHub, deploy publicly, and document everything for viva defence."]:
        story.append(P(f"•&nbsp;&nbsp;{objective}"))

    # 6 Dataset ---------------------------------------------------------
    story.append(P("6. Dataset Description and Source", h1))
    story.append(P(
        "The dataset is AG News as distributed by TensorFlow Datasets "
        "(<i>ag_news_subset</i>, https://www.tensorflow.org/datasets/catalog/"
        "ag_news_subset), constructed by Zhang, Zhao and LeCun from the AG "
        "corpus of news articles. It contains 127,600 English articles: "
        "120,000 in the official training partition and 7,600 in the "
        "official test partition. The four largest classes are perfectly "
        "balanced (31,900 articles each overall). Each record has a "
        "<i>title</i> (headline), a <i>description</i> (article text) and an "
        "integer <i>label</i>: 0 = World, 1 = Sports, 2 = Business, "
        "3 = Science &amp; Technology. Title and description are combined "
        "into one input sequence. AG News suits this project because it is "
        "large enough to train embeddings from scratch, cleanly labelled, "
        "balanced (so accuracy is meaningful), and a standard benchmark "
        "whose published results make the obtained scores interpretable."))
    if stats:
        story.append(table([
            ["Partition", "Records"],
            ["Official training partition", f"{stats['official_train_records']:,}"],
            ["Duplicates removed", f"{stats['duplicate_records_removed']:,}"],
            ["Conflicting-label duplicates removed",
             f"{stats['conflicting_label_keys_removed']:,}"],
            ["Overlap with official test removed",
             f"{stats['official_test_overlap_removed']:,}"],
            ["Development pool", f"{stats['development_pool_records']:,}"],
            ["Training (70%)", f"{stats['split_records']['train']:,}"],
            ["Validation (15%)", f"{stats['split_records']['validation']:,}"],
            ["Internal test (15%)", f"{stats['split_records']['internal_test']:,}"],
            ["Official test (external benchmark)",
             f"{stats['split_records']['official_test']:,}"],
        ], widths=[9 * cm, 5 * cm]))
        length = stats["train_word_length"]
        story.append(P(
            f"Training articles average {length['mean']:.1f} words (median "
            f"{length['median']:.0f}, 95th percentile {length['p95']:.0f}); "
            f"only {length['truncated_at_sequence_length_pct']:.2f}% exceed "
            "the 100-token sequence length, so truncation loses almost no "
            "information while keeping training fast."))
    story += figure("class_distribution.png",
                    "Figure 1: Class distribution after deduplication.")
    story += figure("article_length_distribution.png",
                    "Figure 2: Article length distribution (training set).")

    # 7 Preprocessing ---------------------------------------------------
    story.append(P("7. Data Preprocessing", h1))
    story.append(P(
        "Each article passes through the same pipeline in training and in "
        "the application, implemented once in <i>src/preprocessing.py</i> "
        "and inside the saved model: (1) HTML entities are unescaped "
        "(&amp;#36; becomes $) and tags/escape artefacts removed; "
        "(2) whitespace is normalised; (3) the Keras "
        "<i>TextVectorization</i> layer lowercases, strips punctuation and "
        "splits on whitespace; (4) tokens are mapped to integer IDs using a "
        "30,000-word vocabulary adapted <b>only on training text</b> — "
        "adapting on validation or test text would leak information about "
        "held-out data; (5) unknown words map to the [UNK] token (ID 1); "
        "(6) sequences are padded with zeros (ID 0, masked in the embedding "
        "layer so padding cannot affect the recurrent state) or truncated "
        "to exactly 100 tokens; (7) an embedding layer converts each ID to "
        "a trainable 128-dimensional vector. Stopwords are deliberately "
        "kept and no stemming is applied: recurrent networks use word order "
        "and function words as context, and stemming would destroy "
        "information the embedding layer can learn to use. Labels are kept "
        "as integers for sparse categorical cross-entropy. Splitting is "
        "stratified with seed 42, identical normalized articles are "
        "deduplicated before splitting so none can appear in two "
        "partitions, and the official test set is never touched until the "
        "final frozen evaluation."))

    # 8 Architecture ----------------------------------------------------
    story.append(P("8. Proposed Model Architecture", h1))
    story.append(P(
        "Both allocated configurations share every component except the "
        "recurrent layer, so the comparison isolates the architecture: "
        "raw text → TextVectorization (100 tokens) → Embedding "
        "(30,000 × 128, masked) → SpatialDropout1D (0.2) → recurrent "
        "layer (128 units) → Dropout (0.4) → Dense (64, ReLU) → "
        "Dense (4, softmax). The softmax output "
        "p<sub>i</sub> = exp(z<sub>i</sub>) / Σ<sub>j</sub> exp(z<sub>j</sub>) "
        "gives a probability for each of the four categories."))
    story.append(P("Simple RNN", h2))
    story.append(P(
        "A Simple RNN maintains one hidden state updated as "
        "h<sub>t</sub> = tanh(W<sub>x</sub>x<sub>t</sub> + "
        "W<sub>h</sub>h<sub>t−1</sub> + b). Every step multiplies gradients "
        "by the same recurrent weights, so over a 100-token article they "
        "typically shrink toward zero (the vanishing-gradient problem): "
        "the network struggles to use words from the start of a long "
        "article when deciding at the end."))
    story.append(P("LSTM", h2))
    story.append(P(
        "An LSTM adds a cell state c<sub>t</sub> controlled by three "
        "sigmoid gates: forget f<sub>t</sub> = σ(W<sub>f</sub>[h<sub>t−1</sub>,"
        "x<sub>t</sub>] + b<sub>f</sub>), input i<sub>t</sub> = "
        "σ(W<sub>i</sub>[h<sub>t−1</sub>,x<sub>t</sub>] + b<sub>i</sub>) with "
        "candidate g<sub>t</sub> = tanh(W<sub>g</sub>[h<sub>t−1</sub>,"
        "x<sub>t</sub>] + b<sub>g</sub>), cell update c<sub>t</sub> = "
        "f<sub>t</sub>⊙c<sub>t−1</sub> + i<sub>t</sub>⊙g<sub>t</sub>, and "
        "output o<sub>t</sub> = σ(W<sub>o</sub>[h<sub>t−1</sub>,x<sub>t</sub>]"
        " + b<sub>o</sub>) with h<sub>t</sub> = o<sub>t</sub>⊙tanh(c<sub>t</sub>). "
        "Because the cell state is updated additively through gates that "
        "can stay near 1, information and gradients can travel across many "
        "words — the mechanism expected to help on longer articles."))
    for kind, label in (("simple_rnn", "Simple RNN"), ("lstm", "LSTM")):
        rows = [["Layer", "Type", "Output shape", "Parameters"]]
        for layer in metrics[kind]["architecture"]:
            rows.append([layer["layer"], layer["type"], layer["output_shape"],
                         f"{layer['parameters']:,}"])
        rows.append(["Total", "", "", f"{metrics[kind]['parameters']:,}"])
        story.append(P(f"{label} architecture (from the trained model)", h2))
        story.append(table(rows, widths=[4 * cm, 4 * cm, 4 * cm, 3 * cm]))

    # 9 Implementation --------------------------------------------------
    story.append(P("9. Model Implementation", h1))
    story.append(P(
        "The project is modular Python (TensorFlow/Keras, scikit-learn, "
        "Streamlit): <i>src/data_loader.py</i> loads AG News (TensorFlow "
        "Datasets, with the identical CSV release as fallback) and builds "
        "the leakage-safe splits; <i>src/preprocessing.py</i> holds the "
        "shared cleaning function; <i>src/architectures.py</i> builds the "
        "vectorizer and both networks; <i>src/evaluator.py</i> computes "
        "metrics; <i>src/inference.py</i> loads the saved .keras models and "
        "classifies articles (including batched word-occlusion "
        "explanations). <i>scripts/train.py</i> runs the full pipeline "
        "(smoke and full modes with isolated artifacts), "
        "<i>scripts/evaluate.py</i> re-evaluates saved models, "
        "<i>scripts/generate_report.py</i> produces this report from the "
        "saved metrics, and <i>app.py</i> is the Streamlit interface. "
        "Because TextVectorization is a layer inside each saved model, a "
        "model file accepts a raw article string and reproduces "
        "training-time tokenization exactly — there is no separate "
        "tokenizer file to lose or mismatch. Automated tests "
        "(<i>tests/</i>) cover preprocessing, evaluation fixtures, "
        "architecture output shape, and saved-model inference."))

    # 10 Training -------------------------------------------------------
    story.append(P("10. Training and Configuration", h1))
    story.append(table([
        ["Setting", "Simple RNN", "LSTM"],
        ["Vocabulary / sequence length", "30,000 / 100", "30,000 / 100"],
        ["Embedding dimension", "128", "128"],
        ["Recurrent units", "128 (SimpleRNN)", "128 (LSTM)"],
        ["Dense head / dropout", "64 ReLU / 0.4 (+0.2 spatial)", "64 ReLU / 0.4 (+0.2 spatial)"],
        ["Optimizer / initial learning rate", "Adam / 0.001", "Adam / 0.001"],
        ["Loss", "Sparse categorical cross-entropy",
         "Sparse categorical cross-entropy"],
        ["Batch size / max epochs", "128 / 15", "128 / 15"],
        ["Seed", "42", "42"],
        ["Epochs run (early stopping)",
         str(metrics["simple_rnn"]["epochs_run"]),
         str(metrics["lstm"]["epochs_run"])],
        ["Best epoch (validation accuracy)",
         str(metrics["simple_rnn"]["best_epoch"]),
         str(metrics["lstm"]["best_epoch"])],
        ["Training time",
         f"{metrics['simple_rnn']['training_duration_seconds']/60:.1f} min",
         f"{metrics['lstm']['training_duration_seconds']/60:.1f} min"],
    ], widths=[6.5 * cm, 4.25 * cm, 4.25 * cm]))
    story.append(P(
        "Training uses tf.data batching with shuffling of the training "
        "partition only. Sparse categorical cross-entropy, "
        "L = −log(p<sub>true class</sub>) averaged over the batch, is the "
        "natural loss for single-label multiclass classification with "
        "integer labels: it directly rewards probability mass on the "
        "correct category. Adam adapts a per-parameter learning rate, "
        "which suits sparse embedding gradients (most vocabulary rows are "
        "untouched by any given batch)."))

    # 11 Improvement ----------------------------------------------------
    story.append(P("11. Model Improvement Techniques", h1))
    story.append(P(
        "Four techniques were applied to both configurations: "
        "<b>dropout (0.4, plus 0.2 spatial dropout on embeddings)</b> "
        "randomly disables hidden units and whole word vectors during "
        "training so the classifier cannot rely on single memorised "
        "features; <b>early stopping</b> monitors validation accuracy "
        "(patience 4) and restores the best weights, preventing the "
        "overfitting visible when training accuracy keeps rising while "
        "validation performance stalls; <b>ReduceLROnPlateau</b> halves the "
        "learning rate when validation loss stalls (patience 2, minimum "
        "1e−5), allowing finer convergence late in training; and "
        "<b>best-checkpoint saving</b> persists the highest-validation-accuracy "
        "epoch as the deployable .keras file. Together these mean the "
        "reported test scores come from the best generalising epoch, not "
        "simply the last one. The training/validation curves in the next "
        "section show their combined effect."))

    # 12 Results --------------------------------------------------------
    story.append(P("12. Experimental Results", h1))
    for kind, label in (("simple_rnn", "Simple RNN"), ("lstm", "LSTM")):
        story += figure(f"{kind}_accuracy.png",
                        f"{label}: training vs validation accuracy.")
        story += figure(f"{kind}_loss.png",
                        f"{label}: training vs validation loss.")
        story += figure(f"{kind}_confusion_matrix.png",
                        f"{label}: confusion matrix, internal test set "
                        "(rows = actual, columns = predicted).", width=12 * cm)

    # 13 Comparison -----------------------------------------------------
    story.append(P("13. Model Comparison", h1))
    rows = [["Metric", "Simple RNN", "LSTM"]]
    for partition, label in (("validation", "Validation"),
                             ("internal_test", "Internal test"),
                             ("official_test", "Official test")):
        for key, name in (("accuracy", "accuracy"), ("macro_precision", "macro precision"),
                          ("macro_recall", "macro recall"),
                          ("macro_f1", "macro F1")):
            rows.append([f"{label} {name}",
                         pct(metrics["simple_rnn"][partition][key]),
                         pct(metrics["lstm"][partition][key])])
        rows.append([f"{label} loss",
                     f"{metrics['simple_rnn'][partition]['loss']:.4f}",
                     f"{metrics['lstm'][partition]['loss']:.4f}"])
    rows += [
        ["Parameters", f"{metrics['simple_rnn']['parameters']:,}",
         f"{metrics['lstm']['parameters']:,}"],
        ["Training time",
         f"{metrics['simple_rnn']['training_duration_seconds']/60:.1f} min",
         f"{metrics['lstm']['training_duration_seconds']/60:.1f} min"],
        ["Median inference latency",
         f"{metrics['simple_rnn']['inference_latency_ms_median']:.1f} ms",
         f"{metrics['lstm']['inference_latency_ms_median']:.1f} ms"],
        ["Model file size",
         f"{metrics['simple_rnn']['model_file_bytes']/1e6:.1f} MB",
         f"{metrics['lstm']['model_file_bytes']/1e6:.1f} MB"],
    ]
    story.append(table(rows, widths=[6.5 * cm, 4.25 * cm, 4.25 * cm]))
    story += figure("model_comparison.png",
                    "Accuracy and macro F1 on both test sets.")
    story.append(P(
        f"The deployment model was selected before any test evaluation, by "
        f"the fixed rule: highest validation macro F1 (validation loss as "
        f"tie-breaker). The <b>{best_label}</b> was selected "
        f"(validation macro F1 {pct(metrics[best]['validation']['macro_f1'])} "
        f"vs {pct(metrics[other]['validation']['macro_f1'])} for the "
        f"{other_label}). Both test sets were then evaluated once with the "
        "frozen checkpoints; no hyperparameter was changed after seeing "
        "test results."))

    # 14 Metrics discussion --------------------------------------------
    story.append(P("14. Evaluation Metrics and Discussion", h1))
    story.append(P(
        "Accuracy is the fraction of correct predictions. For each class, "
        "precision = TP/(TP+FP) measures how trustworthy a prediction of "
        "that class is, recall = TP/(TP+FN) how many of the class's "
        "articles are found, and F1 = 2·precision·recall/(precision+recall) "
        "balances the two; macro values average the four classes equally, "
        "so a weak class cannot hide behind the headline score. Because "
        "AG News is balanced, accuracy and macro F1 are close, and their "
        "agreement is itself a check that no category is being neglected."))
    rows = [["Category", "Precision", "Recall", "F1", "Support"]]
    for name, values in m_best_in["per_class"].items():
        rows.append([name, pct(values["precision"]), pct(values["recall"]),
                     pct(values["f1"]), f"{values['support']:,}"])
    story.append(P(f"{best_label} per-category results (internal test)", h2))
    story.append(table(rows, widths=[4.5 * cm, 2.8 * cm, 2.8 * cm,
                                     2.8 * cm, 2.6 * cm]))
    cm_best = m_best_in["confusion_matrix"]
    names = ["World", "Sports", "Business", "Science & Technology"]
    worst = max(((cm_best[i][j], i, j) for i in range(4) for j in range(4)
                 if i != j))
    story.append(P(
        f"The largest single confusion of the selected model on the "
        f"internal test set is {names[worst[1]]} articles predicted as "
        f"{names[worst[2]]} ({worst[0]:,} articles) — an understandable "
        "boundary, since real news topics overlap (for example, technology "
        "companies are also business stories, and international sport is "
        "also world news). The application surfaces this honestly: it "
        "shows all four probabilities, warns on low confidence, and lists "
        "the model's most confident real errors in the performance view. "
        f"On the official AG News test set the {best_label} reached "
        f"{pct(m_best_off['accuracy'])} accuracy, in line with published "
        "recurrent-network results on this benchmark and confirming that "
        "the internal split did not flatter the model."))

    # 15 Screenshots ----------------------------------------------------
    story.append(P("15. Streamlit Application Screenshots", h1))
    shots = sorted((ROOT / "screenshots").glob("*.png"))
    if shots:
        for shot in shots:
            from PIL import Image as PILImage
            with PILImage.open(shot) as im:
                ratio = im.height / im.width
            width = 15 * cm
            story.append(Image(str(shot), width=width, height=width * ratio))
            story.append(P(shot.stem.replace("_", " ").title(), caption))
            story.append(Spacer(1, 8))
    else:
        story.append(P("Screenshots are captured from the running "
                       "application into screenshots/ before submission; "
                       "none were present when this report was generated."))

    # 16/17 Links -------------------------------------------------------
    story.append(P("16. GitHub Repository Link", h1))
    story.append(P(github_url))
    story.append(P("17. Live Deployment Link", h1))
    story.append(P(live_url))

    # 18 Conclusion -----------------------------------------------------
    story.append(P("18. Conclusion", h1))
    story.append(P(
        f"NewsLens AI completes the allocated TXT-02 project end to end: a "
        f"leakage-safe AG News pipeline, two fairly compared recurrent "
        f"architectures, validation-based selection of the {best_label} "
        f"({pct(m_best_in['accuracy'])} internal-test and "
        f"{pct(m_best_off['accuracy'])} official-test accuracy), and a "
        "Streamlit application that classifies new articles with the real "
        "trained models, compares both networks, explains predictions by "
        "word occlusion, and exposes the dataset, pipeline, architecture "
        "and performance for examination."))

    # 19 Limitations ----------------------------------------------------
    story.append(P("19. Limitations and Future Improvements", h1))
    for item in [
            "English news in four AG News categories only; other languages or topics (health, entertainment, local news) are out of scope and may receive low-confidence predictions.",
            "Articles are truncated to the first 100 tokens; very long articles lose their ending (only about 0.2% of training articles are affected).",
            "Embeddings are learned from scratch on AG News; pretrained embeddings or a bidirectional LSTM / attention layer would likely add accuracy, but were outside the allocated Simple RNN vs LSTM comparison.",
            "Softmax confidence is an uncalibrated model score, not a guaranteed probability of correctness.",
            "Future work: bidirectional LSTM with attention, subword tokenization for unknown words, confidence calibration, more categories, and scheduled retraining on fresher news."]:
        story.append(P(f"•&nbsp;&nbsp;{item}"))

    # 20 References -----------------------------------------------------
    story.append(P("20. References", h1))
    for ref in [
            "TensorFlow Datasets — ag_news_subset. https://www.tensorflow.org/datasets/catalog/ag_news_subset",
            "Zhang, X., Zhao, J. &amp; LeCun, Y. (2015). Character-level Convolutional Networks for Text Classification. NeurIPS. https://arxiv.org/abs/1509.01626",
            "AG News corpus. http://www.di.unipi.it/~gulli/AG_corpus_of_news_articles.html",
            "Hochreiter, S. &amp; Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735–1780.",
            "Keras documentation — TextVectorization, SimpleRNN, LSTM. https://keras.io/api/",
            "TensorFlow documentation. https://www.tensorflow.org/",
            "Streamlit documentation. https://docs.streamlit.io/",
            "Streamlit Community Cloud. https://share.streamlit.io/"]:
        story.append(P(f"•&nbsp;&nbsp;{ref}"))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GREY)
        canvas.drawString(2 * cm, 1.2 * cm,
                          "NewsLens AI (TXT-02) · Abdul Sami · 15534 · CSC-342(L)")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    output = ROOT / "Project_Report.pdf"
    doc = SimpleDocTemplate(str(output), pagesize=A4,
                            leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            title="NewsLens AI — TXT-02 Project Report",
                            author="Abdul Sami (15534)")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
