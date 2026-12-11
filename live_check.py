"""Recent-news coverage search for claims without a usable fact-check rating.

This module reports coverage patterns, not whether a claim is true. Google News
RSS is an unofficial feed and can change or limit requests.
"""
import html
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


NEWS_RSS_URL = "https://news.google.com/rss/search"
RELEVANCE_THRESHOLD = 0.28

# This is a configurable name list, not an endorsement or quality guarantee.
ESTABLISHED_OUTLETS = (
    "reuters", "associated press", "ap news", "bbc", "the hindu",
    "press trust of india", "ndtv", "indian express", "hindustan times",
    "times of india", "the guardian", "al jazeera", "bloomberg", "npr",
    "new york times", "washington post", "cnbc", "dw", "france 24",
    "the economic times", "mint", "wion", "pib", "financial times",
    "wall street journal",
)
DISPUTE = re.compile(
    r"\b(fact[- ]check(?:ed|ing)?|debunk\w*|hoax|false claim|fake claim|"
    r"misleading claim|no evidence for|baseless claim|unfounded claim)\b", re.I
)
STOP = set("""the a an is are was were will would to of in on at for and or that this it has have had be been with
from by as after before about according says said claim claims claimed alleged report reported viral post people
during just into over under also than then there their they them which while who whom what when where why how""".split())


def keyword_query(claim, max_terms=8):
    """Build a compact query with numbers and likely named entities first."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", claim or "")
    selected, seen = [], set()
    for word in words:
        lowered = word.lower()
        if lowered in STOP or len(lowered) < 3 or lowered in seen:
            continue
        seen.add(lowered)
        selected.append(word)

    # Ignore the sentence-initial capitalized word when prioritizing entities;
    # otherwise the first word (often "The" or "A") gets a false advantage.
    entities, other = [], []
    for index, word in enumerate(selected):
        original_index = words.index(word)
        likely_entity = (word[0].isdigit() or
                         (word[0].isupper() and original_index > 0))
        (entities if likely_entity else other).append(word)
    return " ".join((entities + other)[:max_terms])


def _parse_date(value):
    try:
        parsed = parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def fetch_news(query, days=14, limit=30):
    try:
        response = requests.get(
            NEWS_RSS_URL,
            params={"q": f"{query} when:{days}d", "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
            headers={"User-Agent": "Mozilla/5.0 NewsLens/1.0"}, timeout=10,
        )
        response.raise_for_status()
        root = ET.fromstring(response.content)
    except requests.exceptions.RequestException as exc:
        return [], f"News search failed: {exc.__class__.__name__}."
    except ET.ParseError:
        return [], "News search returned an unreadable response."

    now = datetime.now(timezone.utc)
    items = []
    for item in root.findall(".//item")[:limit]:
        source = item.find("source")
        publisher = source.text.strip() if source is not None and source.text else "Unknown publisher"
        title = html.unescape(item.findtext("title", ""))
        suffix = " - " + publisher
        if title.endswith(suffix):
            title = title[:-len(suffix)]
        description = html.unescape(re.sub(r"<[^>]+>", " ", item.findtext("description", "")))
        description = re.sub(r"\s+", " ", description).strip()
        published = _parse_date(item.findtext("pubDate", ""))
        # Apply the requested time window locally too. Entries without a date
        # cannot safely be described as recent, so leave them out.
        if not published or not (0 <= (now - published).total_seconds() <= days * 86400):
            continue
        items.append({
            "title": title,
            "publisher": publisher,
            "url": item.findtext("link", ""),
            "date": published.strftime("%d %b %Y %H:%M UTC") if published else "Date not provided",
            "published_at": published,
            "description": description,
        })
    return items, ""


def corroborate_claim(claim, days=14):
    query = keyword_query(claim)
    result = {"level": "No matching coverage", "note": "", "query": query,
              "window_days": days, "publishers": 0, "established": 0,
              "disputed": 0, "articles": [], "error": ""}
    if not query:
        result["note"] = "The claim had too few searchable words."
        return result

    items, error = fetch_news(query, days)
    if error:
        result.update(level="Search error", error=error)
        return result
    if not items:
        result["note"] = f"No recent news results were returned for: {query}"
        return result

    # Compare each headline and description with the claim. Headline similarity
    # is weighted more strongly so a matching sidebar snippet cannot carry a hit.
    docs = [claim] + [f"{item['title']} {item['title']} {item['description']}" for item in items]
    try:
        vectors = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(docs)
        scores = cosine_similarity(vectors[0:1], vectors[1:])[0]
    except ValueError:
        result["note"] = "The claim and news results did not contain enough comparable wording."
        return result

    best_by_publisher = {}
    for item, score in zip(items, scores):
        if score < RELEVANCE_THRESHOLD:
            continue
        publisher_key = re.sub(r"\W+", " ", item["publisher"].lower()).strip()
        if publisher_key not in best_by_publisher or score > best_by_publisher[publisher_key]["similarity"]:
            best_by_publisher[publisher_key] = {**item, "similarity": float(score)}

    articles = sorted(best_by_publisher.values(), key=lambda article: -article["similarity"])
    result["articles"] = articles
    result["publishers"] = len(articles)  # distinct publisher names, not verified independence
    result["established"] = sum(
        any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", article["publisher"].lower())
            for name in ESTABLISHED_OUTLETS)
        for article in articles
    )
    result["disputed"] = sum(bool(DISPUTE.search(article["title"])) for article in articles)

    count, established, disputed = result["publishers"], result["established"], result["disputed"]
    if count and disputed and disputed / count >= 0.3:
        result["level"] = "Some headlines dispute or debunk the claim"
        result["note"] = "This is a headline-keyword signal, not a verified contradiction. Open the linked coverage."
    elif count >= 3 and established >= 2:
        result["level"] = "Reported by multiple outlets"
        result["note"] = "Several distinct publisher names appear in recent results. This does not prove independence or truth."
    elif count >= 2 or established >= 1:
        result["level"] = "Some recent coverage"
        result["note"] = "Limited matching coverage so far. Developing stories and search results can change."
    elif count == 1:
        result["level"] = "One matching outlet"
        result["note"] = "Only one distinct publisher name matched. Treat this as limited coverage, not confirmation."
    else:
        result["note"] = f"News results were found for '{query}', but none matched the claim closely enough."
    return result
