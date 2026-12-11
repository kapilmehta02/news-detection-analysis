# NewsLens

NewsLens is a Streamlit application for reviewing factual claims in news articles. It extracts candidate claims, searches Google Fact Check Tools for published reviews, and summarizes the evidence available for each claim.

NewsLens also includes a TF-IDF and Logistic Regression model that identifies language patterns associated with the labels in its training dataset. This model output is shown separately from fact-check evidence and is not an article credibility verdict.

## What it does

1. **Accepts an article** as pasted text or fetches a page from an HTTP or HTTPS URL.
2. **Extracts candidate claims** using sentence splitting and a set of factual-language heuristics.
3. **Lets the user review claims** in a collapsed section before analysis. Claims can be edited, removed, or added; use one claim per line.
4. **Searches Google Fact Check Tools** for each reviewed claim and shows returned reviews, publishers, ratings, review dates, and source links.
5. If no usable direct fact-check rating is found, **searches Google News RSS** for related coverage and shows article links, publishers, and dates as background context. These articles are not treated as fact-check verdicts.
6. **Compares wording** between the submitted claim and each fact-checked statement with TF-IDF cosine similarity. Related matches are shown as context but do not count as direct evidence.
7. **Shows the results side by side:** online fact-check evidence and the ML language-pattern prediction each get their own panel. Evidence counts are also shown as a compact horizontal chart, and sections reveal gently as they enter the viewport. Claim-by-claim reviews and source links are tucked into a collapsed details section.
8. **Summarizes direct-match ratings** as Evidence Supports, Evidence Contradicts, Mixed Evidence, or Insufficient Evidence, while showing the model's predicted dataset label pattern and class probabilities separately.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit user interface, article extraction, claim matching, API search, and evidence summaries |
| `fake_news_detection.ipynb` | Dataset cleaning, duplicate audit, model training, evaluation, and artifact generation |
| `dataset/Fake.csv`, `dataset/True.csv` | Labeled articles used by the training notebook |
| `news_model.pkl`, `tfidf_vectorizer.pkl` | Saved model artifacts loaded by the app |
| `requirements.txt` | Python dependencies |
| `.streamlit/secrets.toml.example` | Example local API secret configuration |

## Run locally

From the project directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local address, usually `http://localhost:8501`. The saved model and vectorizer must be in the project root. The included artifacts are ready for the app; the notebook can regenerate them.

## Configure Google Fact Check Tools

Create `.streamlit/secrets.toml` in the project directory:

```toml
GOOGLE_FACT_CHECK_API_KEY = "your-key"
```

For a hosted Streamlit app, add the same setting in the app's Secrets configuration. The example file is `.streamlit/secrets.toml.example`.

Keep `.streamlit/secrets.toml` and the local `api_key` file private. They are excluded by `.gitignore`. Without a configured key, the app reports a configuration error; a successful search with no results is reported separately.

When analysis is run, each reviewed claim is sent to Google Fact Check Tools as a search query.

## Model training and evaluation

Open `fake_news_detection.ipynb` and run the duplicate-aware training and evaluation section. It:

- Cleans article content and checks for duplicate content and conflicting labels.
- Excludes conflicting content and removes duplicate cleaned articles before splitting.
- Creates stratified training, validation, and held-out test partitions.
- Fits TF-IDF only on training text and evaluates Logistic Regression.
- Reports classification metrics, ROC-AUC, average precision, and Brier score.
- Plots a probability calibration curve and prints false-positive and false-negative examples.
- Refits on training plus validation data and saves `news_model.pkl` and `tfidf_vectorizer.pkl`.

The model's probabilities describe its fit to the training dataset. They are not calibrated real-world credibility scores, and high test accuracy does not establish that the model can verify news claims.

## Evidence and limitations

- **No fact-check result does not mean true or false.** It means the searched database returned no result for that query.
- **Recent news coverage is context, not verification.** When a claim lacks a usable direct fact-check rating, NewsLens searches Google News RSS for recent coverage, compares article wording with the claim, and groups results by publisher name. Publisher names do not prove that reports are independent, and the coverage does not change the claim's evidence category. Google News RSS is unofficial and may change or rate-limit requests.
- **Coverage labels are heuristic.** “Reported by multiple outlets” describes distinct publisher names in matching search results. The established-outlet count uses a configurable name list, and dispute flags use selected headline phrases; neither verifies accuracy or proves a real disagreement.
- **API errors are separate from no-result searches.** Network, service, and missing-key errors are surfaced for the affected claim.
- **A direct match is based primarily on shared wording.** TF-IDF cannot fully understand meaning, context, or paraphrases. Simple polarity checks flag some obvious opposite statements, but matching thresholds are provisional.
- **Related matches are context only.** Their ratings are excluded from claim and article evidence counts.
- **Ratings are publisher verdicts.** NewsLens groups common wording into broad categories; review the original fact-check to understand its reasoning.
- **Automatic claim extraction is heuristic.** Review and edit the extracted claims before running the search.
- **The training data has limitations.** Dataset labels can reflect source, topic, time period, or writing style. The model should not be used as a truth detector.

## Deployment outline

1. Push the project files and model artifacts to a GitHub repository. Do not upload local secrets.
2. Create a Streamlit Community Cloud app connected to that repository, with `app.py` as the main file.
3. Add `GOOGLE_FACT_CHECK_API_KEY` in the hosted app's Secrets settings.
4. Open the public URL and check article input, claim editing, fact-check results, live coverage results, and API or search error states. The live search requires network access to Google News RSS, but no additional API key.
