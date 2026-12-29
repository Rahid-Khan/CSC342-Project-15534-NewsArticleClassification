# NewsLens AI — News Article Classification (TXT-02)

**Student:** Abdul Sami · **Registration:** 15534
**Course:** CSC-342(L) Artificial Neural Networks and Deep Learning
**University:** City University of Science and Information Technology, Peshawar
**Instructor:** Muhammad Salman · **Presentation:** Wednesday, 30 December 2026

- **GitHub repository:** https://github.com/Rahid-Khan/CSC342-Project-15534-NewsArticleClassification
- **Live Streamlit app:** to be added after Streamlit Community Cloud deployment and public verification — see `docs/deployment_guide.md`

## Description

NewsLens AI assigns an English news headline/article to one of four
topics — **World, Sports, Business, or Science & Technology** — using
recurrent neural networks trained on AG News. Two allocated
configurations, a **Simple RNN** and an **LSTM**, are trained under
identical conditions and compared fairly; the deployment model is
selected by validation macro F1 only. The Streamlit app provides live
classification with class probabilities, side-by-side model comparison,
word-occlusion explanations, a dataset explorer, an NLP pipeline
explorer, an architecture explorer, and a performance dashboard. Every
prediction comes from the trained Keras models — no hardcoded
predictions, no keyword rules, no external LLM.

## Problem statement

News is published faster than people can organise it. Given a headline
and/or article description, predict exactly one of four topic categories
with a probability distribution, evaluated on data never used for
training or model selection, through a public web interface. This is a
topic classifier, not a fact checker.

## Dataset

AG News via TensorFlow Datasets (`ag_news_subset`):
https://www.tensorflow.org/datasets/catalog/ag_news_subset

127,600 articles (official train 120,000 / official test 7,600), four
balanced classes (0 World, 1 Sports, 2 Business, 3 Science &
Technology). After deduplication and removal of official-test overlap,
the development pool is split stratifiably 70/15/15 (seed 42) into
train / validation / internal test; the official test set is kept
untouched as an external benchmark. See `dataset/dataset_information.txt`
and `results/dataset_statistics.json`.

## Model architecture

```mermaid
flowchart TD
    A[Raw article text] --> B[TextVectorization: 30k vocab, 100 tokens]
    B --> C[Embedding: 128-d, masked]
    C --> S[SpatialDropout1D 0.2]
    S --> D[Simple RNN 128 units]
    S --> E[LSTM 128 units]
    D --> F[Dropout 0.4]
    E --> F
    F --> G[Dense 64, ReLU]
    G --> H[Dense 4, softmax]
```

Both models share vocabulary, sequence length, embeddings, data split,
optimizer (Adam, lr 0.001), loss (sparse categorical cross-entropy),
batch size (128) and improvement techniques (dropout, early stopping,
learning-rate reduction, best-checkpoint saving). The only difference
is the recurrent layer.

## Results

| Metric | Simple RNN | LSTM |
|---|---|---|
| Validation accuracy | 89.37% | 90.76% |
| Validation macro F1 | 89.35% | 90.77% |
| Internal test accuracy | 89.09% | 91.00% |
| Internal test macro F1 | 89.05% | 91.00% |
| Official AG News test accuracy | 89.09% | 90.58% |
| Official AG News test macro F1 | 89.07% | 90.59% |
| Parameters | 3,881,412 | 3,980,100 |
| Best epoch (validation accuracy) | 8 | 2 |
| Median inference latency | 77.2 ms | 77.8 ms |

**Selected deployment model: LSTM** (highest validation macro F1, rule fixed before test evaluation).

Full metrics, per-class scores, confusion matrices and error examples:
`results/metrics.json`, `results/model_comparison.csv`, `results/figures/`.

## Technologies

Python 3.12 · TensorFlow/Keras 2.18 · TensorFlow Datasets · NumPy ·
Pandas · scikit-learn · Matplotlib · Streamlit · ReportLab · Pytest

## Folder structure

```text
app.py                  Streamlit application (6 views)
src/                    config, preprocessing, data_loader, architectures,
                        evaluator, inference
scripts/                train.py, evaluate.py, generate_report.py,
                        verify_project.py
models/                 simple_rnn.keras, lstm.keras, model_metadata.json
results/                metrics.json, model_comparison.csv, histories,
                        predictions.csv, figures/
dataset/                dataset_information.txt, sample_articles.json
notebooks/              model_training.ipynb
docs/                   viva_preparation.md, presentation_guide.md,
                        deployment_guide.md, system_architecture.md
tests/                  pytest suite
screenshots/            application screenshots
Project_Report.pdf      academic report (20 sections)
```

## Installation and running

```bash
python -m venv .venv
# Windows PowerShell:  .\.venv\Scripts\Activate.ps1
# Linux/macOS:         source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Training and evaluation

```bash
python -m pip install -r requirements-dev.txt
python -m scripts.train --mode smoke --model all   # quick pipeline check
python -m scripts.train --mode full --model all    # final training + evaluation
python -m scripts.evaluate --model all             # re-evaluate saved models
python -m pytest tests/ -v
python -m scripts.generate_report                  # rebuild Project_Report.pdf
python -m scripts.verify_project                   # submission checklist
```

Smoke artifacts are isolated in `models/smoke/` and `results/smoke/` and
are never reported as final results.

## Screenshots

![Classifier prediction](screenshots/01_classifier_prediction.png)

![Performance comparison](screenshots/02_performance_comparison.png)

![NLP pipeline](screenshots/03_nlp_pipeline.png)

## Limitations

English news in four categories only; articles truncated to 100 tokens;
embeddings learned from scratch; softmax confidence is an uncalibrated
score, not a guarantee of correctness. Future work: bidirectional LSTM
with attention, subword tokenization, calibration, more categories.

## References

- TensorFlow Datasets, ag_news_subset — https://www.tensorflow.org/datasets/catalog/ag_news_subset
- Zhang, Zhao & LeCun (2015), Character-level Convolutional Networks for Text Classification — https://arxiv.org/abs/1509.01626
- Hochreiter & Schmidhuber (1997), Long Short-Term Memory, Neural Computation 9(8)
- Keras API — https://keras.io/api/ · Streamlit — https://docs.streamlit.io/
