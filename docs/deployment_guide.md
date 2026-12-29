# Deployment Guide — NewsLens AI (TXT-02)

The repository and the public deployment must be under **Abdul Sami's own
GitHub account** (individual project rule). These are the exact steps;
they take about 10 minutes. Do not invent the URLs — copy the real ones
into `docs/links.json`, `README.md`, and regenerate the report.

## 1. Create the GitHub repository

1. Sign in at https://github.com/ with your own account.
2. New repository, name exactly:
   `CSC342-Project-15534-NewsArticleClassification`
3. Public, no README/.gitignore/license initialisation (the project
   already contains them).

## 2. Push the project

From the project folder (the one containing `app.py`):

```bash
git init
git add .
git commit -m "NewsLens AI TXT-02: Simple RNN vs LSTM news classification"
git branch -M main
git remote add origin https://github.com/<your-username>/CSC342-Project-15534-NewsArticleClassification.git
git push -u origin main
```

`.gitignore` already excludes the raw dataset, smoke artifacts and
virtual environments. The two trained models in `models/` (about 15 MB
each) **must** be committed — the deployed app loads them.

## 3. Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. **Create app** → select the repository above, branch `main`,
   main file path `app.py`.
3. Advanced settings: Python **3.12** (TensorFlow 2.18.1 in
   `requirements.txt` supports it).
4. Deploy. First build installs TensorFlow and can take several minutes.
5. Open the public URL signed out / in a private window. Test:
   - classify one sample from each of the four categories,
   - Compare models, NLP Pipeline, Performance views,
   - empty-input validation message.
6. Wake the app again on the morning of Wednesday 30 December 2026
   (free apps sleep when idle) and run one sample prediction before
   the presentation.

## 4. Record the real links

Create `docs/links.json`:

```json
{
  "github_url": "https://github.com/<your-username>/CSC342-Project-15534-NewsArticleClassification",
  "live_url": "https://<your-app>.streamlit.app"
}
```

Then update the two link lines in `README.md`, run
`python -m scripts.generate_report`, and push the updated
`README.md`, `docs/links.json` and `Project_Report.pdf`.

## Troubleshooting

- **App fails to start / TensorFlow import error:** check the Python
  version is 3.12 and `requirements.txt` was not edited.
- **Model file not found:** `models/simple_rnn.keras` and
  `models/lstm.keras` were not committed — check `git status`.
- **Slow first prediction:** normal; TensorFlow and the model load once
  and are then cached.
