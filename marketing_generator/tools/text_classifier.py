"""
Rule-based sentence classifier for market research text.
No training data or model download required — pure keyword matching.
"""

import json
import re
from pathlib import Path

# ── Keyword sets ──────────────────────────────────────────────────────────────
_COMPETITOR_KEYWORDS = {
    "offers", "provides", "features", "supports", "includes",
    "launches", "releases", "announces", "platform", "solution",
    "product", "service", "app", "tool", "software",
}

_TREND_KEYWORDS = {
    "growing", "increasing", "trend", "market", "demand",
    "billion", "million", "projected", "forecast", "expected",
    "rising", "adoption", "shift", "surge", "growth",
    "%", "cagr", "report", "study", "research",
}

_PAIN_KEYWORDS = {
    "struggle", "difficult", "problem", "lack", "missing",
    "frustrated", "frustrating", "hate", "expensive", "complicated",
    "inefficient", "slow", "broken", "fails", "poor",
    "unable", "cannot", "hard to", "no way", "limiting",
}

_OPPORTUNITY_KEYWORDS = {
    "opportunity", "gap", "underserved", "potential", "untapped",
    "no one", "nobody", "unmet", "niche", "emerging",
    "overlooked", "neglected", "demand for", "need for", "missing",
}


def _load_competitor_names() -> set[str]:
    """Load known competitor names from entities.json, ignoring garbage entries."""
    entities_path = Path(__file__).parent.parent / "output" / "entities.json"
    if not entities_path.exists():
        return set()
    try:
        data = json.loads(entities_path.read_text(encoding="utf-8"))
        names = set()
        for name in data.get("competitors", []):
            # Skip entries that look like navigation/UI text (non-ASCII or very long)
            if len(name) <= 30 and name.replace(" ", "").isascii():
                names.add(name.lower().strip())
        return names
    except Exception:
        return set()


def classify_sentence(sentence: str) -> str:
    """
    Classify a single sentence into one of five categories.
    Returns: COMPETITOR_FEATURE | MARKET_TREND | CUSTOMER_PAIN | OPPORTUNITY | OTHER
    """
    lower = sentence.lower()
    words = set(re.findall(r"\b\w+\b", lower))

    competitor_names = _load_competitor_names()

    # Check for known competitor names first (highest specificity)
    for name in competitor_names:
        if name in lower:
            return "COMPETITOR_FEATURE"

    pain_score       = len(words & _PAIN_KEYWORDS)
    opportunity_score = len(words & _OPPORTUNITY_KEYWORDS)
    trend_score      = len(words & _TREND_KEYWORDS)
    competitor_score = len(words & _COMPETITOR_KEYWORDS)

    # Opportunity wins ties with pain (more actionable for SWOT)
    scores = {
        "CUSTOMER_PAIN":      pain_score,
        "OPPORTUNITY":        opportunity_score,
        "MARKET_TREND":       trend_score,
        "COMPETITOR_FEATURE": competitor_score,
    }

    best_label, best_score = max(scores.items(), key=lambda x: x[1])
    return best_label if best_score > 0 else "OTHER"


def classify_text(text: str) -> dict[str, list[str]]:
    """
    Split text into sentences and classify each one.
    Returns a dict mapping category name → list of sentences.
    """
    categories: dict[str, list[str]] = {
        "COMPETITOR_FEATURE": [],
        "MARKET_TREND":       [],
        "CUSTOMER_PAIN":      [],
        "OPPORTUNITY":        [],
        "OTHER":              [],
    }

    # Split on sentence-ending punctuation, keeping reasonable chunks
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    for raw in sentences:
        sentence = raw.strip()
        if len(sentence) < 10:   # skip fragments
            continue
        label = classify_sentence(sentence)
        categories[label].append(sentence)

    return categories


def format_classified(classified: dict[str, list[str]]) -> str:
    """
    Render classified sentences as a clean labelled block for LLM context.
    Sections with no sentences are omitted.
    """
    label_display = {
        "COMPETITOR_FEATURE": "COMPETITOR FEATURES",
        "MARKET_TREND":       "MARKET TRENDS",
        "CUSTOMER_PAIN":      "CUSTOMER PAIN POINTS",
        "OPPORTUNITY":        "OPPORTUNITIES",
        "OTHER":              "OTHER OBSERVATIONS",
    }

    lines = ["=== PRE-CLASSIFIED RESEARCH ==="]
    for key in ["COMPETITOR_FEATURE", "MARKET_TREND", "CUSTOMER_PAIN", "OPPORTUNITY", "OTHER"]:
        sentences = classified.get(key, [])
        if not sentences:
            continue
        lines.append(f"\n{label_display[key]}:")
        for s in sentences:
            lines.append(f"  - {s}")

    return "\n".join(lines)
