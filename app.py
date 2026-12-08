import os
import re
import html
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

import joblib
import requests
import streamlit as st
import trafilatura
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(page_title="NewsLens | Evidence review", page_icon="🔎", layout="wide")

DIRECT_MATCH_THRESHOLD = 0.50
RELATED_MATCH_THRESHOLD = 0.25
CONFIDENCE_THRESHOLD = 70
FACT_CHECKS_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
NEWS_RSS_URL = "https://news.google.com/rss/search"


@st.cache_resource
def load_models():
    return joblib.load("news_model.pkl"), joblib.load("tfidf_vectorizer.pkl")


model, tfidf = load_models()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def get_article_headline(article):
    first_line = next((line.strip() for line in (article or "").splitlines() if line.strip()), "")
    if not first_line:
        return "Article analysis"
    if len(first_line) > 140:
        first_line = re.split(r"(?<=[.!?])\s+", first_line, maxsplit=1)[0]
    if len(first_line) > 140:
        first_line = first_line[:137].rsplit(" ", 1)[0] + "…"
    return first_line


def extract_claims(article):
    article = re.sub(r"\s+", " ", article or "")
    sentences = re.split(r"(?<=[.!?])\s+", article)
    factual_indicators = (
        "confirmed", "announced", "reported", "revealed", "found", "discovered",
        "published", "conducted", "launched", "landed", "approved", "rejected",
        "increased", "decreased", "caused", "resulted", "according to", "study found",
        "research found", "scientists found", "researchers found", "officials said",
        "government said", "claims that", "claimed that", "alleges that", "alleged that",
        "shows that", "states that", "demonstrated", "proves that",
    )
    opinion_indicators = (
        "i think", "i believe", "in my opinion", "obviously", "ridiculous", "nonsense",
        "shocking", "amazing", "wonderful", "sparked debate", "caused controversy",
        "social media users", "critics say",
    )
    factual_verbs = {"is", "was", "were", "has", "have", "had", "did", "made", "won", "lost", "received", "created", "built", "died", "arrested", "sent", "occurred"}
    scored = []
    for index, sentence in enumerate(sentences):
        sentence = sentence.strip()
        words = sentence.lower().split()
        if len(words) < 7:
            continue
        score = 4 * sum(phrase in sentence.lower() for phrase in factual_indicators)
        score += 2 * any(word in factual_verbs for word in words)
        score += 2 * bool(re.search(r"\d+", sentence))
        score += 2 * (len(re.findall(r"\b[A-Z][a-z]+\b", sentence)) >= 2)
        score -= 4 * sum(phrase in sentence.lower() for phrase in opinion_indicators)
        score += max(0, 3 - index)
        if score >= 2:
            scored.append((score, index, sentence))
    scored.sort(key=lambda row: (-row[0], row[1]))
    claims, seen = [], set()
    for _, _, sentence in scored:
        key = re.sub(r"\W+", " ", sentence.lower()).strip()
        if key not in seen:
            seen.add(key)
            claims.append(sentence)
        if len(claims) == 5:
            break
    if not claims:
        claims = [s.strip() for s in sentences if len(s.split()) >= 7][:5]
    return claims


def get_api_key():
    try:
        return st.secrets.get("GOOGLE_FACT_CHECK_API_KEY") or os.getenv("GOOGLE_FACT_CHECK_API_KEY")
    except Exception:
        return os.getenv("GOOGLE_FACT_CHECK_API_KEY")


def search_fact_checks(query):
    """Return (results, attempted_queries, successful_query, error_message)."""
    api_key = get_api_key()
    if not api_key:
        return [], [], "", "Fact-check API key is not configured. Add GOOGLE_FACT_CHECK_API_KEY to Streamlit secrets."
    original_query = query.strip()[:1000]
    words = re.findall(r"\b[\w'-]+\b", original_query.lower())
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "will", "would", "to", "of", "in", "on", "at", "for", "and", "or", "that", "this", "it", "has", "have", "had", "be", "been", "with", "from", "by", "as", "after", "before", "about", "according", "says", "said", "claim", "claims", "claimed", "alleged", "report", "reported", "viral", "post", "circulating", "social", "media", "people", "believe", "frequently", "repeated", "online", "many"}
    shorter_query = " ".join(word for word in words if word not in stop_words)[:250]
    queries = [original_query]
    if shorter_query and shorter_query.lower() != original_query.lower():
        queries.append(shorter_query)
    for current_query in queries:
        try:
            response = requests.get(FACT_CHECKS_URL, params={"query": current_query, "key": api_key, "languageCode": "en", "pageSize": 5}, timeout=15)
            response.raise_for_status()
            results = response.json().get("claims", [])
        except requests.exceptions.RequestException as exc:
            return [], queries[:queries.index(current_query) + 1], "", f"Fact-check service request failed: {exc.__class__.__name__}."
        except (ValueError, AttributeError):
            return [], queries[:queries.index(current_query) + 1], "", "Fact-check service returned an unreadable response."
        if results:
            return results, queries[:queries.index(current_query) + 1], current_query, ""
    return [], queries, "", ""


def search_news_coverage(query, limit=5):
    """Find recent news coverage for context; these are not fact-check verdicts."""
    try:
        response = requests.get(
            NEWS_RSS_URL,
            params={"q": query[:500], "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
            headers={"User-Agent": "Mozilla/5.0 NewsLens/1.0"},
            timeout=10,
        )
        response.raise_for_status()
        root = ET.fromstring(response.content)
    except requests.exceptions.RequestException as exc:
        return [], f"News coverage search failed: {exc.__class__.__name__}."
    except ET.ParseError:
        return [], "News coverage search returned an unreadable response."

    items = []
    for item in root.findall(".//item")[:limit]:
        source = item.find("source")
        description = item.findtext("description", "")
        description = html.unescape(re.sub(r"<[^>]+>", " ", description))
        description = re.sub(r"\s+", " ", description).strip()
        items.append({
            "title": html.unescape(item.findtext("title", "News article")),
            "publisher": source.text.strip() if source is not None and source.text else "News publisher",
            "url": item.findtext("link", ""),
            "date": item.findtext("pubDate", "Date not provided"),
            "description": description,
        })
    return items, ""


def classify_fact_check_rating(rating):
    """Map common fact-check verdict language conservatively."""
    text = re.sub(r"[^a-z0-9]+", " ", str(rating).lower()).strip()
    if not text:
        return "Insufficient"
    if any(phrase in text for phrase in ("not entirely true", "not necessarily true", "not proven", "unproven", "unsubstantiated", "no evidence", "cannot be verified", "unable to verify", "unclear")):
        return "Insufficient"
    mixed_patterns = (r"\b(partly|partially|half|mostly) (true|false|accurate|inaccurate)\b", r"\b(one|two) pinocchio(s)?\b", r"\bmixed\b", r"\b(true|false) but\b", r"\b(misleading|missing context|out of context)\b")
    if any(re.search(pattern, text) for pattern in mixed_patterns):
        return "Mixed"
    contradiction_patterns = (r"\b(false|fake|inaccurate|incorrect|debunked|fabricated|baseless|untrue|pants on fire|four pinocchios|three pinocchios)\b", r"\bnot (true|accurate|correct)\b")
    if re.search(r"\bnot false\b", text):
        return "Insufficient"
    if any(re.search(pattern, text) for pattern in contradiction_patterns):
        return "Contradicts"
    support_patterns = (r"\b(true|correct|accurate|verified|confirmed|two pinocchios|one pinocchio)\b", r"\bmostly true\b")
    if any(re.search(pattern, text) for pattern in support_patterns):
        return "Supports"
    return "Insufficient"


def assess_claim_match(original_claim, fact_checked_claim):
    a, b = clean_text(original_claim), clean_text(fact_checked_claim)
    if not a or not b:
        return "Uncertain Match", 0.0
    try:
        vectors = TfidfVectorizer(stop_words="english").fit_transform([a, b])
        score = float(cosine_similarity(vectors[0:1], vectors[1:2])[0][0])
    except ValueError:
        return "Uncertain Match", 0.0
    # Lexical similarity cannot resolve negation or opposite claims. Flag obvious
    # polarity flips and require the reviewer to inspect the source before use.
    polarity = (r"\bnot\b", r"\bno\b", r"\bnever\b", r"\bfalse\b", r"\btrue\b", r"\bcan\b", r"\bcannot\b", r"\bincreas(?:e|ed|es|ing)\b", r"\bdecreas(?:e|ed|es|ing)\b", r"\b(?:win|wins|won|lose|loses|lost)\b", r"\bapprov(?:e|ed|es|ing)\b", r"\breject(?:s|ed|ing)?\b")
    flips = any(bool(re.search(p, a)) != bool(re.search(p, b)) for p in polarity)
    if score >= DIRECT_MATCH_THRESHOLD and flips:
        return "Related Match", score * 100
    if score >= DIRECT_MATCH_THRESHOLD:
        return "Direct Match", score * 100
    if score >= RELATED_MATCH_THRESHOLD:
        return "Related Match", score * 100
    return "Uncertain Match", score * 100


def deduplicate_results(results):
    unique, seen = [], set()
    for result in results:
        text = result.get("text", "").strip().lower()
        reviews = result.get("claimReview", [])
        key = (text, tuple(sorted((r.get("url", "").strip().lower(), r.get("title", "").strip().lower()) for r in reviews)))
        if key not in seen:
            seen.add(key)
            unique.append(result)
    return unique


def get_review_date(review):
    return review.get("reviewDate") or review.get("publicationDate") or "Date not provided"


def review_claims(claims):
    totals = {"Supports": 0, "Contradicts": 0, "Mixed": 0, "Insufficient": 0}
    records = []
    counts = {"with_results": 0, "direct_matches": 0, "no_results": 0, "errors": 0, "coverage_claims": 0, "coverage_articles": 0, "coverage_errors": 0}
    for claim in claims:
        fact_checks, queries, successful_query, error = search_fact_checks(claim)
        record = {"claim": claim, "assessment": "Insufficient", "status": "", "queries": queries, "results": [], "coverage": [], "coverage_error": ""}
        if error:
            record["status"] = error
            counts["errors"] += 1
            totals["Insufficient"] += 1
        else:
            fact_checks = deduplicate_results(fact_checks)
        if not error and not fact_checks:
            record["status"] = "No matching fact-check found"
            counts["no_results"] += 1
            totals["Insufficient"] += 1
        elif not error:
            counts["with_results"] += 1
            direct_categories = []
            for result in fact_checks:
                checked_text = result.get("text", "Fact-checked statement not provided")
                quality, similarity = assess_claim_match(claim, checked_text)
                reviews = []
                for review in result.get("claimReview", []):
                    rating = review.get("textualRating", "Rating not provided")
                    category = classify_fact_check_rating(rating)
                    reviews.append({
                        "publisher": review.get("publisher", {}).get("name", "Unknown publisher"),
                        "rating": rating,
                        "category": category,
                        "date": get_review_date(review),
                        "url": review.get("url", ""),
                    })
                    if quality == "Direct Match":
                        direct_categories.append(category)
                record["results"].append({"text": checked_text, "quality": quality, "similarity": similarity, "reviews": reviews})
            usable = [item for item in direct_categories if item != "Insufficient"]
            if any(item["quality"] == "Direct Match" for item in record["results"]):
                counts["direct_matches"] += 1
            if "Mixed" in usable or ("Supports" in usable and "Contradicts" in usable):
                record["assessment"] = "Mixed"
            elif "Contradicts" in usable:
                record["assessment"] = "Contradicts"
            elif "Supports" in usable:
                record["assessment"] = "Supports"
            totals[record["assessment"]] += 1

        # Broader reporting provides context for claims with no usable direct rating.
        if record["assessment"] == "Insufficient":
            record["coverage"], record["coverage_error"] = search_news_coverage(claim)
            counts["coverage_articles"] += len(record["coverage"])
            if record["coverage"]:
                counts["coverage_claims"] += 1
            if record["coverage_error"]:
                counts["coverage_errors"] += 1
        records.append(record)
    return {"records": records, "totals": totals, "counts": counts}


def evidence_distribution_chart(totals):
    categories = (
        ("Supports", "Supports", "#49c79a"),
        ("Contradicts", "Contradicts", "#ff7373"),
        ("Mixed", "Mixed", "#ffad62"),
        ("Insufficient", "Not enough evidence", "#8b95a5"),
    )
    maximum = max(max(totals.values(), default=0), 1)
    rows = []
    chart_summary = []
    for key, label, color in categories:
        count = int(totals.get(key, 0))
        chart_summary.append(f"{label}: {count}")
        width = count / maximum * 100
        rows.append(
            f'<div class="evidence-row"><span class="evidence-label">{label}</span>'
            f'<div class="evidence-track" role="presentation"><div class="evidence-fill" '
            f'style="width:{width:.1f}%;background:{color};"></div></div>'
            f'<span class="evidence-count">{count}</span></div>'
        )
    accessible_summary = html.escape("Claim counts by evidence category. " + ". ".join(chart_summary))
    return f'<div class="evidence-chart" role="img" aria-label="{accessible_summary}">' + "".join(rows) + "</div>"


st.markdown("""
<style>
.block-container {max-width: 1240px; padding-top: 1.5rem; padding-bottom: 4rem;}
[data-testid="stAppViewContainer"] {background: radial-gradient(ellipse at 50% -10%, rgba(255,111,35,.13), transparent 38%), #080a0f;}
[data-testid="stHeader"] {background: transparent;}
.hero {position: relative; overflow: hidden; text-align: center; padding: 1.2rem 2rem 3rem; border: 1px solid #252830; border-radius: 26px; background: radial-gradient(ellipse at 50% 110%, rgba(255,108,34,.23), transparent 45%), linear-gradient(145deg,#11141b,#090b10 62%); color: #f7f7f8; margin-bottom: 2.3rem; box-shadow: 0 24px 80px rgba(0,0,0,.24);}
.hero-brand {font-size: .9rem; font-weight: 800; letter-spacing: .18em; color: #f6f6f7;}
.hero-dot {color: #ff782f;}
.hero-badge {display: inline-block; margin-top: 2.1rem; padding: .42rem .85rem; border: 1px solid rgba(255,125,50,.34); border-radius: 999px; background: rgba(255,114,42,.11); color: #ff9a61; font-size: .72rem; font-weight: 700; letter-spacing: .1em;}
.hero h1 {max-width: 850px; margin: 1rem auto .8rem; color: #f8f8fa; font-size: clamp(2.6rem,6vw,4.5rem); line-height: 1.04; letter-spacing: -.045em;}
.hero p {max-width: 700px; margin: 0 auto; color: #aeb2bc; font-size: 1.08rem; line-height: 1.65;}
div[data-testid="stMetric"] {background: #11151c; padding: 1rem; border: 1px solid #292d35; border-radius: 14px; color: #f5f8fc !important;}
div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"],
div[data-testid="stMetric"] label {color: #b6bac3 !important; opacity: 1 !important;}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {color: #ff995e !important;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-color: #292d35 !important; border-radius: 16px; background: rgba(16,19,25,.78);}
div[data-testid="stExpander"] {border: 1px solid #292d35; border-radius: 14px; background: #0e1117;}
div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea {background: #11151c; border-color: #30343d; border-radius: 12px;}
button[kind="primary"] {border: 0; border-radius: 999px; background: linear-gradient(100deg,#ff702a,#ff8d3d); color: #17100c; font-weight: 750; box-shadow: 0 8px 28px rgba(255,111,42,.24); transition: transform .18s ease, box-shadow .18s ease;}
button[kind="primary"]:hover {transform: translateY(-1px); box-shadow: 0 11px 34px rgba(255,111,42,.34); color: #17100c;}
button:not([kind="primary"]) {border-radius: 12px;}
a {color: #ff9a61 !important;}
.evidence-chart {display:flex; flex-direction:column; gap:.68rem; margin:.8rem 0 1.1rem;}
.evidence-row {display:grid; grid-template-columns:9.3rem minmax(40px,1fr) 1.6rem; align-items:center; gap:.7rem; font-size:.88rem;}
.evidence-label {color:#c4c7cf;}
.evidence-track {height:.58rem; overflow:hidden; border-radius:999px; background:#252a33;}
.evidence-fill {height:100%; border-radius:inherit; transform-origin:left center;}
.evidence-count {color:#f1f2f4; font-weight:700; text-align:right;}
</style>
<div class="hero"><div class="hero-brand">NEWSLENS<span class="hero-dot">●</span></div><div class="hero-badge">CLAIM CHECKING, MADE CLEAR</div><h1>Read beyond the headline.</h1><p>Check what published fact-checkers say, explore related coverage, and compare it with the model’s language-pattern prediction.</p></div>
""", unsafe_allow_html=True)

with st.expander("How to use NewsLens", expanded=False):
    st.write("Paste an article or fetch it from a URL. Review or edit the extracted claims, then analyze. External fact-check ratings only count when the result is a direct match; related matches are shown for context.")

st.subheader("1. Add a news article")
st.caption("Paste the article text below, or fetch it from a link. NewsLens will summarize published fact-check evidence; it won’t guess when evidence is missing.")
url_col, fetch_col = st.columns([5, 1], vertical_alignment="bottom")
with url_col:
    article_url = st.text_input("Article URL", placeholder="https://example.com/news/article")
with fetch_col:
    fetch_clicked = st.button("Fetch article", use_container_width=True)
if fetch_clicked:
    parsed = urlparse(article_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        st.error("Enter a complete http or https article URL.")
    else:
        try:
            with st.spinner("Fetching and extracting article text…"):
                response = requests.get(article_url, headers={"User-Agent": "Mozilla/5.0 NewsLens/1.0"}, timeout=15)
                response.raise_for_status()
                extracted = trafilatura.extract(response.text, url=article_url, favor_precision=True, include_comments=False, include_tables=False)
            if extracted:
                st.session_state.article_text = extracted
                st.success("Article text extracted. Review it before analysis.")
            else:
                st.error("The page loaded, but NewsLens could not extract article text. Paste the text manually.")
        except requests.exceptions.RequestException as exc:
            st.error(f"Could not fetch this page ({exc.__class__.__name__}). Check the URL or paste the article text.")

article_text = st.text_area("Article text", height=260, placeholder="Paste the article or headline here…", key="article_text")
auto_claims = extract_claims(article_text) if article_text.strip() else []
claim_default = "\n".join(auto_claims)
if st.session_state.get("claims_article_snapshot") != article_text:
    st.session_state.reviewed_claims = claim_default
    st.session_state.claims_article_snapshot = article_text
with st.expander("Review or edit the claims NewsLens found", expanded=False):
    st.caption("NewsLens picks up to five possible factual claims. Edit or remove any that do not represent what the article says. One claim per line.")
    claims_text = st.text_area("Claims to check", height=150, key="reviewed_claims", label_visibility="collapsed", placeholder="One claim per line")
claims = [line.strip(" •\t") for line in claims_text.splitlines() if line.strip(" •\t")]

if article_text.strip():
    st.caption(f"{len(claims)} possible claim(s) ready to check. You can review them above.")
else:
    st.caption("Paste an article or enter a URL to get started.")
analyze = st.button("Check this article", type="primary", use_container_width=True, disabled=not article_text.strip())
if analyze:
    if not claims:
        st.warning("No claims were found. Add a claim in the review section, then check again.")
    else:
        with st.spinner("Searching published fact-checks and other news coverage…"):
            cleaned = clean_text(article_text)
            vector = tfidf.transform([cleaned])
            prediction = int(model.predict(vector)[0])
            probabilities = model.predict_proba(vector)[0]
            evidence = review_claims(claims)
        st.session_state.analysis = {
            "article_text": article_text,
            "claims": claims,
            "prediction": prediction,
            "probabilities": probabilities.tolist(),
            "evidence": evidence,
        }

analysis = st.session_state.get("analysis")
if analysis and analysis.get("article_text") == article_text:
    st.divider()
    evidence = analysis["evidence"]
    totals = evidence["totals"]
    counts = evidence["counts"]
    assessed = len(analysis["claims"]) - totals["Insufficient"]
    if counts["errors"] and assessed == 0:
        result_title = "We couldn’t complete the fact-check search"
        result_message = "A service or configuration issue prevented NewsLens from checking the claims. Try again later or check the API setup."
        result_kind = "error"
    elif assessed == 0:
        result_title = "Not enough fact-check evidence yet"
        result_message = f"NewsLens checked {len(analysis['claims'])} claim(s), but found no usable direct fact-check evidence. That does not mean the claims are true or false."
        result_kind = "info"
    elif totals["Mixed"] or (totals["Supports"] and totals["Contradicts"]):
        result_title = "The fact-check evidence is mixed"
        result_message = f"Direct fact-checks support {totals['Supports']} claim(s), contradict {totals['Contradicts']}, and give mixed ratings for {totals['Mixed']}. Review the sources and context."
        result_kind = "warning"
    elif totals["Contradicts"]:
        result_title = "Some checked claims are contradicted"
        result_message = f"Direct fact-checks contradict {totals['Contradicts']} claim(s). {totals['Insufficient']} other claim(s) still lack enough direct evidence. Open the sources before drawing a conclusion."
        result_kind = "error"
    elif totals["Supports"]:
        result_title = "Some checked claims are supported"
        result_message = f"Direct fact-checks support {totals['Supports']} claim(s). {totals['Insufficient']} other claim(s) still lack enough direct evidence. This does not verify every statement in the article."
        result_kind = "success"
    else:
        result_title = "The fact-check evidence is mixed"
        result_message = "Some direct matches had mixed ratings or could not be clearly categorized. Review the sources for context."
        result_kind = "warning"

    st.header("Analysis overview")
    st.caption("Compare published fact-check evidence with the model’s language-pattern prediction. They are separate signals.")
    evidence_col, model_col = st.columns([1.15, 0.85], gap="large")
    with evidence_col:
        st.subheader("Online fact-check evidence")
        with st.container(border=True):
            st.markdown(f"### {result_title}")
            if result_kind == "success":
                st.success(result_message)
            elif result_kind == "warning":
                st.warning(result_message)
            elif result_kind == "error":
                st.error(result_message)
            else:
                st.info(result_message)
            st.markdown("**Claims by evidence category**")
            st.markdown(evidence_distribution_chart(totals), unsafe_allow_html=True)
            st.caption(f"{assessed} of {len(analysis['claims'])} claim(s) had a usable direct fact-check match. {counts['errors']} fact-check search error(s); {counts['no_results']} claim(s) had no fact-check result.")
            if counts["coverage_articles"]:
                st.info(f"Found {counts['coverage_articles']} other news article(s) across {counts['coverage_claims']} claim(s). These provide context; they are not fact-check verdicts.")
            elif counts["coverage_errors"]:
                st.caption("The separate news coverage search could not be completed for some claims.")

    with model_col:
        st.subheader("ML language pattern")
        prediction = analysis["prediction"]
        probabilities = analysis["probabilities"]
        confidence = float(max(probabilities) * 100)
        predicted_label = "Real-like" if prediction == 1 else "Fake-like"
        with st.container(border=True):
            st.metric("Prediction", predicted_label)
            st.metric("Top class probability", f"{confidence:.1f}%")
            st.caption("This is the model’s strongest language-pattern class, not a factual verdict.")
            st.progress(float(probabilities[1]), text=f"Real-like: {probabilities[1] * 100:.1f}%")
            st.progress(float(probabilities[0]), text=f"Fake-like: {probabilities[0] * 100:.1f}%")
            confidence_label = "Higher model confidence" if confidence >= CONFIDENCE_THRESHOLD else "Low model confidence"
            st.caption(f"{confidence_label} (the app’s threshold is {CONFIDENCE_THRESHOLD}%).")

    with st.expander("What do these results mean?", expanded=False):
        st.markdown("- **Supports:** A direct fact-check match has a supporting rating.\n- **Contradicts:** A direct match has a rating that contradicts the claim.\n- **Mixed:** Ratings are partial, contextual, or conflict with each other.\n- **Not enough evidence:** No usable direct fact-check rating was found. This does not mean true or false.")

    with st.expander("Show claim assessments and sources", expanded=False):
        for index, record in enumerate(evidence["records"], start=1):
            st.markdown(f"**Claim {index}: {record['assessment']}**")
            st.write(record["claim"])
            if record["status"] == "No matching fact-check found":
                st.caption("No fact-check result found for this claim. This does not establish whether it is true or false.")
            elif record["status"]:
                st.error(record["status"])
            if record["coverage"]:
                st.markdown("**Other online news coverage**")
                st.caption("These articles may add context. They have not been rated as fact-check evidence by NewsLens.")
                for article in record["coverage"]:
                    with st.container(border=True):
                        st.write(article["title"])
                        st.caption(f"{article['publisher']} · {article['date']}")
                        if article["url"]:
                            st.link_button("Open article", article["url"])
                    if article["description"]:
                        st.caption(article["description"][:400])
            elif record["coverage_error"]:
                st.caption(record["coverage_error"])
            for result in record["results"]:
                with st.expander(f"{result['quality']} · {result['similarity']:.0f}% wording similarity · {result['text'][:100]}"):
                    st.write("**Fact-checked statement:**", result["text"])
                    st.caption("Wording similarity is only a guide. Check that the claim, context, and time period really match.")
                    if not result["reviews"]:
                        st.caption("No publisher rating was included in this result.")
                    for review in result["reviews"]:
                        st.write(f"**Publisher:** {review['publisher']}  ")
                        st.write(f"**Rating:** {review['rating']} → **{review['category']}**  ")
                        st.write(f"**Review date:** {review['date']}")
                        if review["url"]:
                            st.markdown(f"[Read original fact-check]({review['url']})")
                        if result["quality"] == "Related Match":
                            st.caption("Related match only; this rating is not included in the summary.")
                        elif result["quality"] == "Uncertain Match":
                            st.caption("Uncertain match; this rating is not included in the summary.")

st.divider()
st.caption("NewsLens supports evidence review. It does not determine whether an article or publisher is credible. Verify claims using the linked original sources.")
