# Presentation Guide — NewsLens AI (TXT-02)

Wednesday 30 December 2026 · Abdul Sami · 15534 · Instructor: Muhammad Salman

**Before you enter:** open the live Streamlit URL, wake the app, run one
sample prediction, and keep the GitHub repository and `Project_Report.pdf`
open in tabs. Keep this project folder on the laptop as an offline backup
(`streamlit run app.py`).

## 5-minute live demonstration script

1. **Problem (30s).** "News is published faster than anyone can sort it.
   My project, TXT-02, automatically assigns an English news article to
   World, Sports, Business, or Science & Technology."
2. **Dataset (30s).** Dataset Explorer view: AG News, 127,600 articles,
   four balanced classes, official 120,000/7,600 split; my development
   pool was deduplicated and split 70/15/15 stratified, seed 42, and the
   official test set stayed untouched as an external benchmark.
3. **Live classification (60s).** Classifier view: load a sample, classify,
   point at the predicted category, confidence, and all four probability
   bars. Then paste a headline the examiner suggests, if offered.
4. **Compare models (30s).** Compare Models button: same article through
   Simple RNN and LSTM; note agreement/disagreement and inference time.
5. **NLP pipeline (60s).** NLP Pipeline view: raw → cleaned → tokens →
   vocabulary IDs → padding to 100 → real embedding values → output.
   Mention: vocabulary learned from training text only (no leakage),
   ID 0 padding is masked, ID 1 is unknown words.
6. **Architecture (45s).** Model Architecture view: identical networks
   except the recurrent layer; explain the LSTM forget/input/output
   gates and the vanishing-gradient problem in one sentence each.
7. **Results (60s).** Performance view: comparison table, training curves,
   confusion matrix. State the selection rule (validation macro F1,
   fixed before test evaluation) and the selected model's internal-test
   and official-test accuracy/F1 from the table. Name the largest
   confusion and why those topics overlap.
8. **Close (15s).** Show the GitHub repository and live URL; state one
   limitation (English, four categories, 100-token truncation) and one
   future improvement (bidirectional LSTM with attention).

## If something fails live

- App asleep/slow: keep talking through the report figures while it wakes.
- No internet: run `streamlit run app.py` locally from the project folder.
- A prediction looks wrong: do not hide it — show the probability bars,
  explain topic overlap and low-confidence warnings. That is error
  analysis, and it earns marks.
