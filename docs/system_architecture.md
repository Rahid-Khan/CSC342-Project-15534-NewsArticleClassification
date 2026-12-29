# System Architecture — NewsLens AI (TXT-02)

```mermaid
flowchart TD
    A[AG News: TensorFlow Datasets ag_news_subset] --> B[Cleaning + deduplication]
    B --> C[Stratified 70/15/15 split, seed 42]
    C --> D[TextVectorization: 30k vocab, 100 tokens, train-only adaptation]
    D --> E[Embedding 128-d, masked]
    E --> S[SpatialDropout1D 0.2]
    S --> F[Model A: Simple RNN 128]
    S --> G[Model B: LSTM 128]
    F --> H[Dropout 0.4 -> Dense 64 ReLU -> Softmax 4]
    G --> H
    H --> I[Validation macro-F1 selection]
    I --> J[Frozen evaluation: internal test + official test]
    J --> K[Saved .keras models + metrics + figures]
    K --> L[Streamlit app: classifier, pipeline, performance]
    K --> M[PDF report + GitHub repository]
    L --> N[Streamlit Community Cloud]
```

Key design decisions:

- TextVectorization lives **inside** each saved model, so inference
  tokenization can never drift from training tokenization.
- Both configurations differ only in the recurrent layer (fair comparison).
- Model selection uses validation macro F1 only; test sets are evaluated
  once with frozen checkpoints.
- The app never downloads the dataset or retrains; it loads cached models
  and precomputed results.
