# Viva Preparation — NewsLens AI (TXT-02)

Abdul Sami · 15534 · CSC-342(L) · Instructor: Muhammad Salman
Answer in your own words; numbers below are your real results.

## Core questions

**1. What problem does your project solve?**
It automatically assigns an English news headline/article to one of four
topics — World, Sports, Business, Science & Technology — with a
probability for each, so news can be organised, searched and routed
without manual reading. It is a topic classifier, not a fact checker.

**2. Which dataset did you use, and why?**
AG News (TensorFlow Datasets `ag_news_subset`): 127,600 English articles,
120,000 official train / 7,600 official test, four perfectly balanced
classes. It is large enough to train embeddings from scratch, cleanly
labelled, and a standard benchmark, so my scores are interpretable
against published results.

**3. What are the input features and output labels?**
Input: the article title + description combined into one text sequence.
Output: one of four labels — 0 World, 1 Sports, 2 Business,
3 Science & Technology — as a softmax probability distribution.

**4. Which preprocessing techniques did you apply?**
HTML-entity unescaping and tag/artefact removal, whitespace
normalisation, lowercasing and punctuation stripping inside the model's
TextVectorization layer, tokenization, a 30,000-word vocabulary adapted
only on training text, unknown-word token, padding/truncation to 100
tokens, and trainable 128-dimensional embeddings with padding masked.
Duplicates were removed before splitting and no article crosses
partitions. I kept stopwords and did not stem, because recurrent
networks use word order and context.

**5. Why RNN / LSTM?**
Text is sequential — meaning depends on word order and context. An RNN
reads tokens one by one carrying a hidden state. A plain RNN suffers
vanishing gradients over long sequences; the LSTM's gated cell state
preserves information and gradients across many words. My allocation
required comparing exactly these two.

**6. Explain your model architecture.**
Raw text → TextVectorization (100 tokens) → Embedding (30,000×128,
masked) → SpatialDropout1D 0.2 → SimpleRNN or LSTM (128 units) → Dropout 0.4 → Dense 64 ReLU →
Dense 4 softmax. Both models are identical except the recurrent layer,
so the comparison is fair. Parameters: RNN 3,881,412, LSTM
3,980,100 (the LSTM has roughly four times the recurrent
parameters because of its three gates plus candidate).

**7. What is an activation function?**
A non-linear function applied to a neuron's output so the network can
learn non-linear patterns. I use tanh/sigmoid inside the recurrent
cells, ReLU in the dense head, and softmax at the output to produce
class probabilities that sum to 1.

**8. What is the purpose of the loss function?**
It measures how wrong the predictions are and provides the gradient
signal for learning. I used sparse categorical cross-entropy,
L = −log(probability of the true class), averaged over the batch —
"sparse" because labels are integers, not one-hot vectors.

**9. Which optimizer did you use, and why?**
Adam, initial learning rate 0.001. It adapts a per-parameter learning
rate, which suits sparse embedding gradients, and converges reliably
without much tuning. ReduceLROnPlateau halves the rate when validation
loss stalls.

**10. What is overfitting?**
Memorising training data instead of learning general patterns: training
accuracy keeps rising while validation loss turns upward. I controlled
it with dropout, early stopping with best-weight restoration, and
best-checkpoint saving, and I monitored it on the validation curves.

**11. How did you improve the model?**
Dropout 0.4 plus spatial dropout 0.2 on embeddings, early stopping (patience 4 on validation accuracy), learning-
rate reduction on plateau, best-checkpoint selection, a 30,000-word
vocabulary, 128-dimensional embeddings and 128 recurrent units, and
leakage-safe deduplication/splitting. The selected model is the best
generalising epoch, not the last epoch.

**12. Explain your training and validation graphs.**
Both accuracies rise and losses fall together early; later the gap
widens as the model starts memorising. The best epoch by validation
accuracy was 8 for the RNN and 2 for the
LSTM; early stopping restored those weights. A small train/validation
gap at the best epoch means limited overfitting.

**13. Which evaluation metrics did you use?**
Accuracy, macro and weighted precision/recall/F1, per-class
precision/recall/F1 with support, confusion matrices, loss, training
time, parameter count, model size and measured inference latency.
Macro F1 averages classes equally so a weak class cannot hide.

**14. What were the results of your model comparison?**
Simple RNN: validation 89.37% accuracy / 89.35% macro F1, internal test 89.09%, official test 89.09%. LSTM: validation 90.76% / 90.77% macro F1, internal test 91.00% accuracy / 91.00% macro F1, official test 90.58% / 90.59%. The LSTM won on every partition, supporting the gating explanation: it retains information across the article better than the plain RNN.
Selection rule, fixed before test evaluation: highest validation macro
F1. Both test sets were evaluated once with frozen checkpoints; the
test set was never used for tuning.

**15. How does your Streamlit application generate predictions?**
The app cleans the typed article with the same function used in
training, loads the saved .keras model (cached), and runs it. Because
TextVectorization is a layer inside the model, tokenization is
identical to training. The softmax output is shown as four probability
bars; nothing is hardcoded or keyword-based.

**16. What is GitHub, and why did you use it?**
A version-controlled hosting platform for source code. It stores the
complete reproducible project — code, models, results, report — and
Streamlit Community Cloud deploys directly from the repository.

**17. How did you deploy your application?**
Pushed the project to my GitHub repository
`CSC342-Project-15534-NewsArticleClassification`, then connected it to
Streamlit Community Cloud with `app.py` as the entry point, Python 3.12
and `requirements.txt`, and tested the public URL signed out.

**18. What are the limitations?**
English news in four categories only; truncation to 100 tokens;
embeddings learned from scratch; softmax confidence is an uncalibrated
score; overlapping topics (technology companies vs business) cause the
main confusions. Future work: bidirectional LSTM with attention,
subword tokenization, calibration, more categories.

## Extra questions

**What is tokenization / padding / vocabulary / OOV / embedding?**
Tokenization splits text into words; the vocabulary maps the 30,000
most useful training words to integer IDs; unknown words get the [UNK]
ID; padding extends short articles to 100 tokens with masked zeros;
embeddings turn each ID into a learned 128-dimensional vector where
similar-context words end up close together.

**What is data leakage, and why a validation set?**
Leakage is held-out information influencing training — e.g. adapting
the vocabulary on test text or duplicate articles in train and test.
I prevented both. Validation is for model/checkpoint selection; the
test sets are touched once, at the end, for an honest final score. I
also kept the official AG News test as an external benchmark.

**What are the LSTM gates?**
Forget gate: what to erase from the cell state. Input gate + candidate:
what new information to store. Output gate: what part of the cell
state becomes the hidden state. The additive cell update is why
gradients survive long sequences.

**Why might the two models disagree on an article?**
Different recurrent dynamics and learned features; on genuinely
overlapping topics both probability distributions are close. The app
shows both distributions instead of pretending certainty.

**How does the explanation feature work?**
Word occlusion: remove one word at a time, re-run the real model in a
batch, and rank words by how much the predicted-class score drops. It
is approximate local sensitivity — not attention, and not proof of the
model's reasoning.
