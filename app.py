"""NewsLens AI -- Streamlit application (TXT-02).

News Article Classification with Simple RNN vs LSTM on AG News.
Every prediction is produced by the trained Keras models in models/;
there are no hardcoded predictions or keyword rules.
Run:  streamlit run app.py
"""
import html
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (APP_NAME, CLASS_COLORS, CLASS_NAMES, COURSE,
                        DATASET_URL, INSTRUCTOR, MODEL_LABELS, PROJECT_ID,
                        PROJECT_TITLE, REGISTRATION, RESULTS_DIR,
                        SEQUENCE_LENGTH, STUDENT_NAME, UNIVERSITY)
from src.inference import (best_model_kind, load_metadata, load_model,
                           occlusion_explanation, predict)
from src.preprocessing import clean_text, validate_article

ROOT = Path(__file__).resolve().parent

def render_table(frame):
    """Render a DataFrame as a Markdown table.

    st.dataframe/st.table need pyarrow, whose current build conflicts
    with numpy 1.26 on Streamlit Cloud and crashed every table view
    live (29 Dec 2026). Markdown tables need no extra dependency.
    """
    df = frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
    if not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index().rename(columns={"index": ""})
    def cell(v):
        return str(v).replace("|", "/").replace("\n", " ")
    header = "| " + " | ".join(cell(c) for c in df.columns) + " |"
    divider = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |"
            for row in df.itertuples(index=False, name=None)]
    st.markdown("\n".join([header, divider] + rows))

st.set_page_config(page_title="NewsLens AI | TXT-02", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
  .block-container {max-width: 1180px; padding-top: 3.2rem;}
  .nl-title {font-size: 2.1rem; font-weight: 800; color:#0F172A; margin:0;}
  .nl-sub {color:#64748B; margin:.2rem 0 1rem 0;}
  .nl-card {background:#F8FAFC; border:1px solid #E2E8F0; border-radius:12px;
            padding:14px 16px; margin-bottom:10px;}
  .nl-pred {font-size:1.9rem; font-weight:800; margin:.1rem 0;}
  .bar-row {display:flex; align-items:center; gap:10px; margin:7px 0;}
  .bar-label {width:170px; font-size:.92rem; color:#0F172A;}
  .bar-track {flex:1; background:#E2E8F0; border-radius:999px; height:14px;}
  .bar-fill {height:14px; border-radius:999px;}
  .bar-val {width:64px; text-align:right; font-variant-numeric:tabular-nums;}
  @media (max-width: 640px){ .bar-label{width:110px;} .nl-title{font-size:1.6rem;} }
  div[data-testid="stMetric"]{background:#F8FAFC;border:1px solid #E2E8F0;
    border-radius:12px;padding:12px 14px;}
  .stButton>button{border-radius:10px;font-weight:600;width:100%;}
  table{width:100%;border-collapse:collapse;font-size:.92rem;}
  th{background:#F1F5F9;text-align:left;padding:8px 10px;
     border-bottom:2px solid #CBD5E1;}
  td{padding:7px 10px;border-bottom:1px solid #E2E8F0;}
  tr:hover td{background:#F8FAFC;}
  .nl-chip{display:inline-block;padding:2px 10px;border-radius:999px;
    font-size:.82rem;font-weight:700;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_json(path):
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


METRICS = load_json(str(RESULTS_DIR / "metrics.json")) or {}
STATS = load_json(str(RESULTS_DIR / "dataset_statistics.json")) or {}
SAMPLES = load_json(str(ROOT / "dataset" / "sample_articles.json")) or []
ERRORS = load_json(str(RESULTS_DIR / "error_examples.json")) or {}
BEST = METRICS.get("best_model") or best_model_kind()


def probability_bars(probabilities):
    rows = []
    order = sorted(range(len(CLASS_NAMES)),
                   key=lambda i: probabilities[CLASS_NAMES[i]], reverse=True)
    for i in order:
        name = CLASS_NAMES[i]
        pct = probabilities[name] * 100
        rows.append(
            f'<div class="bar-row"><div class="bar-label">{html.escape(name)}</div>'
            f'<div class="bar-track"><div class="bar-fill" '
            f'style="width:{pct:.2f}%;background:{CLASS_COLORS[i]}"></div></div>'
            f'<div class="bar-val">{pct:.2f}%</div></div>')
    st.markdown("".join(rows), unsafe_allow_html=True)


def show_result(result, heading="Prediction"):
    idx = result["class_index"]
    st.markdown(f"### {heading}")
    st.markdown(
        f'<div class="nl-pred" style="color:{CLASS_COLORS[idx]}">'
        f'{html.escape(result["predicted_class"])}</div>', unsafe_allow_html=True)
    st.write(f"**Confidence (softmax score):** {result['confidence']*100:.2f}%  |  "
             f"**Model:** {MODEL_LABELS[result['selected_model']]}  |  "
             f"**Inference time:** {result['inference_time_ms']:.1f} ms  |  "
             f"**Words:** {result['word_count']}")
    ranked = sorted(result["class_probabilities"].items(),
                    key=lambda kv: kv[1], reverse=True)
    conf = result["confidence"]
    level, bg, fg = (("High confidence", "#DCFCE7", "#166534") if conf >= 0.80
                     else ("Moderate confidence", "#FEF9C3", "#854D0E")
                     if conf >= 0.50 else
                     ("Low confidence", "#FEE2E2", "#991B1B"))
    st.markdown(
        f'<span class="nl-chip" style="background:{bg};color:{fg}">{level}</span>'
        f'&nbsp; Runner-up: <b>{html.escape(ranked[1][0])}</b> '
        f'({ranked[1][1]*100:.2f}%) · margin '
        f'{(ranked[0][1]-ranked[1][1])*100:.2f} points',
        unsafe_allow_html=True)
    probability_bars(result["class_probabilities"])
    for warning in result["warnings"]:
        st.warning(warning)


def header():
    st.markdown(f'<div style="font-size:2.1rem;font-weight:800;color:#0F172A;'
                f'line-height:1.15;margin:0">{APP_NAME}</div>',
                unsafe_allow_html=True)
    st.markdown(
        f'<p class="nl-sub">News intelligence, simplified. Classify English news '
        f'articles into World, Sports, Business, or Science &amp; Technology with '
        f'recurrent neural networks trained on AG News. &nbsp;|&nbsp; '
        f'{PROJECT_ID} · {STUDENT_NAME} · {REGISTRATION}</p>',
        unsafe_allow_html=True)
    best_acc = None
    if METRICS.get(BEST):
        best_acc = METRICS[BEST]["internal_test"]["accuracy"] * 100
    cols = st.columns(4)
    cols[0].metric("AG News records", "127,600")
    cols[1].metric("Topic categories", "4")
    cols[2].metric("Trained models", "RNN + LSTM")
    cols[3].metric(f"Best model ({MODEL_LABELS.get(BEST,'-')}) test accuracy",
                   f"{best_acc:.2f}%" if best_acc else "Unavailable")



@st.cache_resource(show_spinner="Loading the trained LSTM model…")
def warm_up_best_model():
    """Load + run the selected model once so the first user prediction
    is fast (Streamlit best practice: cache_resource for ML models)."""
    try:
        predict(BEST, "Warm up", "The market rose today after strong earnings reports.")
        return True
    except Exception:
        return False

# ---------------------------------------------------------------- classifier
def view_classifier():
    header()
    warm_up_best_model()
    if "history" not in st.session_state:
        st.session_state.history = []
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("### Article classifier")
        sample_labels = ["— Choose a sample article —"] + [
            f"{s['category']}: {s['title'][:70]}" for s in SAMPLES]
        choice = st.selectbox("Sample article (real AG News test article)",
                              sample_labels)
        if choice != sample_labels[0]:
            sample = SAMPLES[sample_labels.index(choice) - 1]
            if st.session_state.get("loaded_sample") != choice:
                st.session_state.headline = sample["title"]
                st.session_state.article = sample["description"]
                st.session_state.loaded_sample = choice
        st.caption("Quick examples:")
        examples = {
            "World": ("Leaders sign peace agreement",
                      "Presidents and prime ministers from twelve countries "
                      "met at the summit and signed a peace agreement to end "
                      "the border conflict, officials said."),
            "Sports": ("Team wins championship final",
                       "The striker scored two goals in the second half as "
                       "the team won the football championship final in "
                       "front of a packed stadium crowd."),
            "Business": ("Stocks rise on strong earnings",
                         "Shares rose sharply after the company reported "
                         "quarterly profits above analyst expectations, "
                         "lifting the stock market to a record high."),
            "Science & Tech": ("New AI processor unveiled",
                               "Researchers unveiled a processor designed to "
                               "improve artificial intelligence efficiency "
                               "while reducing energy consumption in data "
                               "centres."),
        }
        ex_cols = st.columns(4)
        for col, (label, (h, a)) in zip(ex_cols, examples.items()):
            def _load(h=h, a=a):
                st.session_state.headline = h
                st.session_state.article = a
            col.button(label, on_click=_load)
        headline = st.text_input("Headline (optional)", key="headline")
        article = st.text_area("Article content", key="article", height=180,
                               placeholder="Paste an English news article or description…")
        uploaded = st.file_uploader("…or upload a .txt file", type=["txt"])
        if uploaded is not None:
            try:
                text = uploaded.read().decode("utf-8")
            except UnicodeDecodeError:
                st.error("That file is not valid UTF-8 text.")
                text = ""
            if text:
                if len(text) > 20000:
                    st.error("File too large (20,000 character limit).")
                else:
                    article = text
                    st.info(f"Loaded {len(text):,} characters from {uploaded.name}.")
        words = len(re.findall(r"\S+", f"{headline} {article}"))
        st.caption(f"{words} words · sequences are padded/truncated to "
                   f"{SEQUENCE_LENGTH} tokens inside the model.")
        model_choice = st.segmented_control(
            "Model", ["Best model", "Simple RNN", "LSTM"],
            default="Best model",
            help=f"Best model was selected on validation macro F1: "
                 f"{MODEL_LABELS.get(BEST, '-')}.") or "Best model"
        kind = {"Best model": BEST, "Simple RNN": "simple_rnn",
                "LSTM": "lstm"}[model_choice]
        b1, b2, b3 = st.columns(3)
        classify = b1.button("Classify article", type="primary")
        compare = b2.button("Compare models")
        def _clear_input():
            st.session_state.headline = ""
            st.session_state.article = ""
            # Keep the current sample marked as loaded so the selector
            # does not immediately repopulate the cleared inputs.
            st.session_state.loaded_sample = choice
        b3.button("Clear input",
                  on_click=_clear_input)
        explain = st.button("Explain prediction (word occlusion)")

    with right:
        st.markdown("### Prediction analysis")
        text = clean_text(f"{headline} {article}")
        if classify or compare or explain:
            ok, message = validate_article(text)
            if not ok:
                st.error(message)
            else:
                try:
                    with st.spinner("Running the trained neural network…"):
                        if compare:
                            results = {k: predict(k, headline, article)
                                       for k in ("simple_rnn", "lstm")}
                            for k, result in results.items():
                                show_result(result, MODEL_LABELS[k])
                                st.divider()
                            agree = (results["simple_rnn"]["predicted_class"]
                                     == results["lstm"]["predicted_class"])
                            st.info("The two models **agree** on this article."
                                    if agree else
                                    "The two models **disagree** on this article. "
                                    "Without the true label, neither can be "
                                    "declared correct here.")
                            result = results[BEST]
                        elif explain:
                            explanation = occlusion_explanation(
                                kind, headline, article)
                            result = explanation["base"]
                            show_result(result)
                            st.markdown("#### Words supporting this prediction")
                            st.caption("Approximate local sensitivity: each word is "
                                       "removed once and the drop in the predicted "
                                       "class score is measured. This is not "
                                       "attention and not proof of reasoning.")
                            if explanation["supporting"]:
                                render_table(pd.DataFrame(
                                    explanation["supporting"]).rename(columns={
                                        "word": "Word",
                                        "impact": "Score drop when removed"}))
                            if explanation["opposing"]:
                                st.markdown("#### Words reducing this score")
                                render_table(pd.DataFrame(
                                    explanation["opposing"]).rename(columns={
                                        "word": "Word",
                                        "impact": "Score change when removed"}))
                        else:
                            result = predict(kind, headline, article)
                            show_result(result)
                    st.session_state.history.append({
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "article_preview": text[:90],
                        "prediction": result["predicted_class"],
                        "confidence_%": round(result["confidence"] * 100, 2),
                        "model": MODEL_LABELS[result["selected_model"]],
                    })
                except FileNotFoundError as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("Prediction failed. Please check the input and "
                             "that the trained model files exist in models/.")
        else:
            st.info("Enter an article and press **Classify article**. "
                    "Probabilities will come directly from the trained model.")
            st.markdown(
                '<div class="nl-card"><b>How it works</b><br>'
                'Clean text → tokenize → pad to 100 tokens → 128-dimensional '
                'embeddings → Simple RNN / LSTM → dropout → dense layer → '
                '4-way softmax.</div>', unsafe_allow_html=True)

    if st.session_state.history:
        st.markdown("### Session history")
        frame = pd.DataFrame(st.session_state.history)
        render_table(frame)
        c1, c2 = st.columns(2)
        c1.download_button("Download history CSV",
                           frame.to_csv(index=False).encode("utf-8"),
                           "newslens_history.csv", "text/csv")
        if c2.button("Clear history"):
            st.session_state.history = []
            st.rerun()


# ---------------------------------------------------------------- dataset
def view_dataset():
    st.markdown("## Dataset Explorer — AG News")
    st.write("AG News (TensorFlow Datasets `ag_news_subset`) contains English "
             "news headlines and descriptions in four balanced categories. "
             f"Source: {DATASET_URL}")
    if STATS:
        cols = st.columns(4)
        cols[0].metric("Original records", f"{STATS['original_records']:,}")
        cols[1].metric("Official train", f"{STATS['official_train_records']:,}")
        cols[2].metric("Official test", f"{STATS['official_test_records']:,}")
        cols[3].metric("Development pool after dedup",
                       f"{STATS['development_pool_records']:,}")
        st.markdown("### Split sizes (70 / 15 / 15, stratified, seed 42)")
        render_table(pd.DataFrame(
            [{"Partition": k, "Records": v}
             for k, v in STATS["split_records"].items()]))
        st.write(f"Duplicates removed: **{STATS['duplicate_records_removed']}** · "
                 f"conflicting-label keys removed: "
                 f"**{STATS['conflicting_label_keys_removed']}** · "
                 f"official-test overlap removed: "
                 f"**{STATS['official_test_overlap_removed']}**. "
                 "No normalized article appears in more than one partition.")
        length = STATS["train_word_length"]
        st.write(f"Training article length: mean **{length['mean']:.1f}** words, "
                 f"median **{length['median']:.0f}**, 95th percentile "
                 f"**{length['p95']:.0f}**; only "
                 f"**{length['truncated_at_sequence_length_pct']:.2f}%** exceed "
                 f"the {SEQUENCE_LENGTH}-token sequence length.")
    for image, caption in (
            ("class_distribution.png", "Class distribution"),
            ("article_length_distribution.png", "Article length distribution")):
        path = RESULTS_DIR / "figures" / image
        if path.exists():
            st.image(str(path), caption=caption)
    if STATS.get("top_words_by_class"):
        st.markdown("### Most frequent content words by category (training set)")
        category = st.selectbox("Category", CLASS_NAMES)
        words = STATS["top_words_by_class"][category]
        render_table(pd.DataFrame(words, columns=["Word", "Count"]))
    if SAMPLES:
        st.markdown("### Sample articles")
        category = st.selectbox("Filter samples", ["All"] + CLASS_NAMES)
        rows = [s for s in SAMPLES if category == "All"
                or s["category"] == category]
        render_table(pd.DataFrame(rows))


# ---------------------------------------------------------------- pipeline
def view_pipeline():
    st.markdown("## NLP Pipeline Explorer")
    st.write("Trace one article through the exact preprocessing used in "
             "training and inference.")
    text = st.text_area("Article", height=120,
                        value="Scientists develop a new AI-powered processor. "
                              "Researchers have unveiled a chip designed to "
                              "improve artificial intelligence efficiency while "
                              "reducing energy consumption.")
    kind = st.radio("Model pipeline", ["simple_rnn", "lstm"], index=1,
                    format_func=lambda k: MODEL_LABELS[k], horizontal=True)
    if not st.button("Trace pipeline", type="primary"):
        return
    ok, message = validate_article(text)
    if not ok:
        st.error(message)
        return
    cleaned = clean_text(text)
    st.markdown("#### 01–02 · Raw → cleaned article")
    st.code(cleaned)
    st.caption("HTML entities unescaped, tags and escape artefacts removed, "
               "whitespace normalised. The model's TextVectorization layer "
               "then lowercases and strips punctuation.")
    try:
        model = load_model(kind)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return
    vectorizer = model.get_layer("text_vectorization")
    import tensorflow as tf
    ids = vectorizer(tf.constant([[cleaned]])).numpy()[0]
    vocab = vectorizer.get_vocabulary()
    tokens = re.findall(r"[a-z0-9']+", cleaned.lower())
    st.markdown("#### 03–06 · Tokens → vocabulary IDs → padding/truncation")
    shown = tokens[:SEQUENCE_LENGTH]
    st.write(" ".join(f"`{t}`" for t in shown))
    rows = [{"position": i + 1, "token": shown[i] if i < len(shown) else "(pad)",
             "token_id": int(ids[i]),
             "status": ("known" if ids[i] > 1 else
                        "unknown [UNK]" if ids[i] == 1 else "padding")}
            for i in range(min(len(shown) + 5, SEQUENCE_LENGTH))]
    render_table(pd.DataFrame(rows))
    st.caption(f"Sequence shape: (1, {SEQUENCE_LENGTH}) · vocabulary size: "
               f"{len(vocab):,} · ID 0 = padding (masked), ID 1 = unknown word.")
    if len(tokens) > SEQUENCE_LENGTH:
        st.warning(f"{len(tokens) - SEQUENCE_LENGTH} token(s) truncated.")
    embedding = model.get_layer("embedding").get_weights()[0]
    st.markdown("#### 07 · Learned embedding representation (first 16 dimensions)")
    emb_rows = []
    for i, token in enumerate(shown[:12]):
        if ids[i] > 0:
            emb_rows.append({"token": token,
                             **{f"d{j}": round(float(embedding[ids[i], j]), 3)
                                for j in range(16)}})
    if emb_rows:
        render_table(pd.DataFrame(emb_rows))
    st.caption("Real values from the trained embedding layer "
               f"(shape {embedding.shape}). Words used in similar contexts "
               "learn similar vectors during training.")
    st.markdown("#### 08–09 · Recurrent network output → category")
    show_result(predict(kind, "", text))


# ---------------------------------------------------------------- architecture
def view_architecture():
    st.markdown("## Model Architecture Explorer")
    kind = st.radio("Architecture", ["simple_rnn", "lstm"], index=1,
                    format_func=lambda k: MODEL_LABELS[k], horizontal=True)
    flow = ("Raw text → TextVectorization (100 tokens) → Embedding (128-d, "
            "masked) → SpatialDropout1D (0.2) → "
            f"{'SimpleRNN' if kind == 'simple_rnn' else 'LSTM'} (128 units) "
            "→ Dropout (0.4) → Dense (64, ReLU) → Dense (4, softmax)")
    st.markdown(f'<div class="nl-card"><b>{MODEL_LABELS[kind]}</b><br>{flow}</div>',
                unsafe_allow_html=True)
    if METRICS.get(kind, {}).get("architecture"):
        render_table(pd.DataFrame(METRICS[kind]["architecture"]).rename(
            columns={"layer": "Layer", "type": "Type",
                     "output_shape": "Output shape",
                     "parameters": "Parameters"}))
        st.write(f"**Total parameters:** {METRICS[kind]['parameters']:,} · "
                 f"**Model file:** {METRICS[kind]['model_file_bytes']/1e6:.1f} MB")
    if kind == "simple_rnn":
        st.write("A Simple RNN keeps one hidden state, updated each step as "
                 "`h_t = tanh(W_x·x_t + W_h·h_(t−1) + b)`. Information from "
                 "early words must survive every later step, so gradients "
                 "can vanish over long sequences.")
    else:
        st.write("An LSTM adds a cell state protected by three sigmoid gates: "
                 "the **forget gate** decides what to erase, the **input gate** "
                 "what new information to store, and the **output gate** what "
                 "to expose as the hidden state. This gated path lets useful "
                 "information and gradients travel across many words, which "
                 "is why LSTM usually beats a plain RNN on text.")
    st.write("Both models are identical except for the recurrent layer — same "
             "vocabulary, embeddings, data split, optimizer (Adam), loss "
             "(sparse categorical cross-entropy) and dropout — so the "
             "comparison isolates the recurrent architecture.")


# ---------------------------------------------------------------- performance
def view_performance():
    st.markdown("## Performance & Comparison")
    if not METRICS.get("simple_rnn"):
        st.warning("No evaluation results found. Run "
                   "`python -m scripts.train --mode full --model all` first.")
        return
    st.info(f"**Selected deployment model: {MODEL_LABELS[BEST]}** — "
            f"{METRICS.get('selection_rule', '')}")
    comparison = []
    for kind in ("simple_rnn", "lstm"):
        m = METRICS[kind]
        comparison.append({
            "Model": MODEL_LABELS[kind],
            "Validation accuracy %": round(m["validation"]["accuracy"] * 100, 2),
            "Validation macro F1 %": round(m["validation"]["macro_f1"] * 100, 2),
            "Internal-test accuracy %": round(m["internal_test"]["accuracy"] * 100, 2),
            "Internal-test macro F1 %": round(m["internal_test"]["macro_f1"] * 100, 2),
            "Official-test accuracy %": round(m["official_test"]["accuracy"] * 100, 2),
            "Official-test macro F1 %": round(m["official_test"]["macro_f1"] * 100, 2),
            "Parameters": f"{m['parameters']:,}",
            "Training (min)": round(m["training_duration_seconds"] / 60, 1),
            "Best epoch": m["best_epoch"],
            "Latency (ms)": round(m["inference_latency_ms_median"], 1),
        })
    render_table(pd.DataFrame(comparison))
    path = RESULTS_DIR / "figures" / "model_comparison.png"
    if path.exists():
        st.image(str(path), caption="Accuracy and macro F1 comparison")

    kind = st.radio("Inspect model", ["simple_rnn", "lstm"],
                    format_func=lambda k: MODEL_LABELS[k], horizontal=True)
    partition = st.radio("Evaluation partition",
                         ["validation", "internal_test", "official_test"],
                         format_func=lambda p: p.replace("_", " ").title(),
                         horizontal=True)
    m = METRICS[kind][partition]
    cols = st.columns(5)
    cols[0].metric("Accuracy", f"{m['accuracy']*100:.2f}%")
    cols[1].metric("Macro precision", f"{m['macro_precision']*100:.2f}%")
    cols[2].metric("Macro recall", f"{m['macro_recall']*100:.2f}%")
    cols[3].metric("Macro F1", f"{m['macro_f1']*100:.2f}%")
    cols[4].metric("Loss", f"{m['loss']:.4f}")
    st.markdown("#### Per-category performance")
    render_table(pd.DataFrame([
        {"Category": name, "Precision %": round(v["precision"] * 100, 2),
         "Recall %": round(v["recall"] * 100, 2),
         "F1 %": round(v["f1"] * 100, 2), "Support": v["support"]}
        for name, v in m["per_class"].items()]))
    st.markdown("#### Confusion matrix (rows = actual, columns = predicted)")
    cm = pd.DataFrame(m["confusion_matrix"], index=CLASS_NAMES,
                      columns=CLASS_NAMES)
    render_table(cm)
    for image, caption in (
            (f"{kind}_accuracy.png", "Training vs validation accuracy"),
            (f"{kind}_loss.png", "Training vs validation loss"),
            (f"{kind}_confusion_matrix.png", "Confusion matrix (internal test)")):
        path = RESULTS_DIR / "figures" / image
        if path.exists():
            st.image(str(path), caption=f"{MODEL_LABELS[kind]} — {caption}")
    if ERRORS.get(kind):
        st.markdown("#### Most confident errors (internal test)")
        st.caption("Real misclassifications, shown for error analysis. "
                   "The test set was not used for tuning.")
        render_table(pd.DataFrame(ERRORS[kind]))


# ---------------------------------------------------------------- project
def view_project():
    st.markdown("## Project Information")
    st.markdown(f"""
| Field | Detail |
|---|---|
| Project | {PROJECT_TITLE} ({PROJECT_ID}) — {APP_NAME} |
| Student | {STUDENT_NAME} |
| Registration | {REGISTRATION} |
| Course | {COURSE} |
| University | {UNIVERSITY} |
| Instructor | {INSTRUCTOR} |
| Dataset | AG News — {DATASET_URL} |
| Models | Simple RNN vs LSTM (TensorFlow/Keras) |
| Interface | Streamlit |
""")
    st.markdown("### Problem statement")
    st.write("News arrives faster than people can read it. This project "
             "automatically assigns an English news headline/article to one "
             "of four topics — World, Sports, Business, or Science & "
             "Technology — using recurrent neural networks that read the "
             "article as a sequence of words. It is a topic classifier, "
             "not a fact checker.")
    st.markdown("### Methodology")
    st.write("AG News (127,600 articles) → cleaning and deduplication → "
             "stratified 70/15/15 train/validation/internal-test split "
             "(official 7,600 test kept as an external benchmark) → "
             "tokenization with a 30,000-word vocabulary learned from "
             "training text only → padding to 100 tokens → trainable "
             "128-dimensional embeddings → Simple RNN and LSTM (128 units) "
             "→ dropout, dense head, softmax → selection by validation "
             "macro F1 → one frozen evaluation on both test sets.")
    st.markdown("### Limitations")
    st.write("English news in four categories only; short or ambiguous "
             "articles and topics outside AG News may be classified with "
             "low confidence. Softmax confidence is a model score, not a "
             "guarantee of correctness. Articles are truncated to the "
             "first 100 tokens.")
    report = ROOT / "Project_Report.pdf"
    if report.exists():
        st.download_button("Download project report (PDF)",
                           report.read_bytes(), "Project_Report.pdf",
                           "application/pdf")
    st.caption("GitHub repository and live deployment links are listed in "
               "the README and project report.")


VIEWS = {
    "Classifier": view_classifier,
    "Dataset Explorer": view_dataset,
    "NLP Pipeline": view_pipeline,
    "Model Architecture": view_architecture,
    "Performance & Comparison": view_performance,
    "Project Information": view_project,
}

with st.sidebar:
    st.markdown(f"## {APP_NAME}")
    st.caption(f"{PROJECT_ID} · {PROJECT_TITLE}\n\n{STUDENT_NAME} · {REGISTRATION}")
    selected = st.radio("View", list(VIEWS), label_visibility="collapsed")
    st.divider()
    st.caption(f"Best model: **{MODEL_LABELS.get(BEST, '-')}**\n\n"
               "Selected by validation macro F1.")
    st.divider()
    st.markdown("[GitHub repository](https://github.com/Rahid-Khan/"
                "CSC342-Project-15534-NewsArticleClassification)")
    st.markdown("[Live app](https://newslens-ai-txt02.streamlit.app/)")

VIEWS[selected]()
st.divider()
st.caption(f"CSC-342(L) · {STUDENT_NAME} · {REGISTRATION} · {APP_NAME} ({PROJECT_ID})")
