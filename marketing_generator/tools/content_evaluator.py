"""
Content quality evaluation for Agent 4 output.
Two checks: VADER sentiment scoring + keyword density from TF-IDF keywords.
"""

import re
from pathlib import Path

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()

# Default keywords file — resolved relative to the project root at call time
_DEFAULT_KEYWORDS = Path(__file__).parent.parent / "output" / "keywords.txt"


# ── Part A: Sentiment scoring ─────────────────────────────────────────────────

def score_sentiment(text: str) -> float:
    """Return VADER compound score for text. Range: -1.0 (negative) to 1.0 (positive)."""
    if not text or not text.strip():
        return 0.0
    return _analyzer.polarity_scores(text)["compound"]


def filter_by_sentiment(items: list[str], threshold: float = 0.2) -> list[str]:
    """
    Return items whose VADER compound score >= threshold.
    If none pass, return the single highest-scoring item so the caller
    always gets at least one result back.
    """
    if not items:
        return []

    scored = [(item, score_sentiment(item)) for item in items]
    passed = [item for item, sc in scored if sc >= threshold]

    if passed:
        return passed

    # All below threshold — return the best one anyway
    best_item = max(scored, key=lambda x: x[1])[0]
    return [best_item]


# ── Part B: Keyword density ───────────────────────────────────────────────────

def _load_keywords(keywords_file: Path) -> list[str]:
    """
    Load and clean keywords from keywords.txt.
    Filters out non-ASCII entries and short tokens so
    noisy scrape artefacts (unicode chars, UI labels) don't pollute results.
    """
    if not keywords_file.exists():
        return []

    clean = []
    for word in keywords_file.read_text(encoding="utf-8").splitlines():
        word = word.strip()
        if len(word) >= 3 and word.isascii() and re.match(r"^[a-zA-Z]", word):
            clean.append(word.lower())
    return clean


def check_keyword_density(
    content: str,
    keywords_file: str | Path = _DEFAULT_KEYWORDS,
) -> dict:
    """
    Count how many TF-IDF keywords from Agent 1 appear in the content.
    Returns:
        {
            "found":   [keywords present],
            "missing": [keywords absent],
            "score":   float percentage (0–100)
        }
    """
    keywords = _load_keywords(Path(keywords_file))
    if not keywords:
        return {"found": [], "missing": [], "score": 0.0}

    content_lower = content.lower()
    found   = [kw for kw in keywords if kw in content_lower]
    missing = [kw for kw in keywords if kw not in content_lower]
    score   = round(len(found) / len(keywords) * 100, 1)

    return {"found": found, "missing": missing, "score": score}


# ── Combined evaluator ────────────────────────────────────────────────────────

def evaluate_content(
    content_text: str,
    keywords_file: str | Path = _DEFAULT_KEYWORDS,
) -> str:
    """
    Run sentiment scoring and keyword density on the full content output.
    Returns a plain-text quality report string.
    """
    # Score each non-trivial line as an independent sentiment "piece"
    lines = [
        line.strip()
        for line in content_text.splitlines()
        if len(line.strip()) > 20
    ]

    if lines:
        scored = [(line, score_sentiment(line)) for line in lines]
        passed = [line for line, sc in scored if sc >= 0.2]
        sentiment_summary = f"{len(passed)}/{len(lines)} pieces passed (threshold >= 0.20)"
        avg_score = round(sum(sc for _, sc in scored) / len(scored), 3)
    else:
        sentiment_summary = "No scoreable content found"
        avg_score = 0.0

    density    = check_keyword_density(content_text, keywords_file=keywords_file)
    kw_score   = density["score"]
    kw_found   = density["found"]
    kw_missing = density["missing"]
    total_kw   = len(kw_found) + len(kw_missing)

    # Recommendation
    sentiment_ok = avg_score >= 0.2
    coverage_ok  = kw_score >= 40

    if sentiment_ok and coverage_ok:
        recommendation = "PASS"
    elif not coverage_ok and sentiment_ok:
        recommendation = "NEEDS REVISION — keyword coverage low, consider adding market terms"
    elif coverage_ok and not sentiment_ok:
        recommendation = "NEEDS REVISION — sentiment too neutral/negative for marketing copy"
    else:
        recommendation = "NEEDS REVISION — both keyword coverage and sentiment are below threshold"

    if not coverage_ok:
        recommendation += "\n  NOTE: Re-run Agent 4 or manually insert missing market keywords."

    missing_display = ", ".join(kw_missing[:10]) or "none"
    if len(kw_missing) > 10:
        missing_display += f" ... (+{len(kw_missing) - 10} more)"

    return (
        "CONTENT QUALITY REPORT:\n"
        f"  Sentiment:         {sentiment_summary}\n"
        f"  Avg Sentiment:     {avg_score} (scale -1.0 to 1.0)\n"
        f"  Keyword Coverage:  {kw_score}% ({len(kw_found)} of {total_kw} keywords present)\n"
        f"  Keywords Found:    {', '.join(kw_found) or 'none'}\n"
        f"  Missing Keywords:  {missing_display}\n"
        f"  Recommendation:    {recommendation}"
    )
