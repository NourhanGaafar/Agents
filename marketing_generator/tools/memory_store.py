"""
SQLite-backed memory store for the marketing pipeline.
Remembers past runs and surfaces relevant past insights as context.
"""

import re
import sqlite3
from datetime import datetime
from pathlib import Path

_DB_PATH = Path(__file__).parent.parent / "output" / "memory.db"

_STOP_WORDS = {
    "the", "and", "for", "with", "this", "that", "from", "have",
    "are", "about", "also", "into", "will", "your", "our", "their",
}

_INDUSTRY_MAP = [
    ({"app", "software", "platform", "tech", "saas", "digital", "tool"}, "Technology"),
    ({"food", "restaurant", "meal", "delivery", "grocery", "cafe", "kitchen"}, "Food & Beverage"),
    ({"health", "fitness", "medical", "wellness", "hospital", "clinic", "pharma"}, "Healthcare"),
    ({"fashion", "clothing", "apparel", "wear", "style", "outfit"}, "Fashion"),
    ({"education", "learning", "school", "university", "student", "course", "tutoring"}, "Education"),
    ({"finance", "banking", "investment", "insurance", "fintech", "payment"}, "Finance"),
    ({"travel", "hotel", "tourism", "flight", "booking", "vacation"}, "Travel"),
    ({"retail", "ecommerce", "shop", "store", "marketplace", "shopping"}, "Retail"),
    ({"gaming", "game", "entertainment", "media", "streaming", "video"}, "Entertainment"),
    ({"real", "estate", "property", "housing", "rent", "realty"}, "Real Estate"),
]


# ── Database setup ────────────────────────────────────────────────────────────

def _connect() -> sqlite3.Connection:
    _DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(str(_DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_table() -> None:
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp        TEXT    NOT NULL,
                company_input    TEXT    NOT NULL,
                industry_guess   TEXT    NOT NULL,
                competitors_found TEXT   NOT NULL,
                market_trends    TEXT    NOT NULL,
                confidence_score REAL    NOT NULL
            )
        """)
        conn.commit()


_ensure_table()


# ── Extraction helpers ────────────────────────────────────────────────────────

def _guess_industry(company_input: str) -> str:
    words = set(re.findall(r"\b\w+\b", company_input.lower()))
    for keywords, industry in _INDUSTRY_MAP:
        if words & keywords:
            return industry
    return "General"


def _extract_competitors(research_text: str) -> str:
    """Return up to 3 competitor names as a comma-separated string."""
    # Normalise line endings so patterns work on Windows files
    text = research_text.replace("\r\n", "\n").replace("\r", "\n")

    # Match "[Name N] - CompetitorName" patterns
    names = re.findall(
        r"\[name\s*\d+\]\s*[-–]?\s*([A-Z][^\n–\-]{2,50}?)(?:\s*[-–]|\n|$)",
        text,
        re.IGNORECASE,
    )
    if not names:
        section = re.search(
            r"competitors?.*?(?=\n\n|\Z)", text, re.DOTALL | re.IGNORECASE
        )
        if section:
            names = re.findall(r"[-•*]\s+([A-Z][^\n,–\-]{2,40})", section.group())

    cleaned = [n.strip().rstrip("–-").strip() for n in names[:3] if n.strip()]
    return ", ".join(cleaned) if cleaned else "unknown"


def _extract_trends(research_text: str) -> str:
    """Return up to 2 trend phrases as a semicolon-separated string."""
    text = research_text.replace("\r\n", "\n").replace("\r", "\n")

    # Match "[Trend ...] Description" — capture rest of line
    trends = re.findall(
        r"\[trend[^\]]*\]\s+([^\n]{10,120})", text, re.IGNORECASE
    )
    if not trends:
        section = re.search(
            r"market trends?.*?(?=\n\n|\Z)", text, re.DOTALL | re.IGNORECASE
        )
        if section:
            trends = re.findall(r"[-•*]\s+([^\n]{10,120})", section.group())

    cleaned = [t.strip()[:100] for t in trends[:2] if t.strip()]
    return "; ".join(cleaned) if cleaned else "unknown"


def _significant_words(text: str) -> set[str]:
    return {
        w for w in re.findall(r"\b[a-z]+\b", text.lower())
        if len(w) > 3 and w not in _STOP_WORDS
    }


# ── Public API ────────────────────────────────────────────────────────────────

def save_run(company: str, research: str, confidence: float) -> None:
    """Extract key facts from research and persist the run to memory.db."""
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO runs
                (timestamp, company_input, industry_guess,
                 competitors_found, market_trends, confidence_score)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                company,
                _guess_industry(company),
                _extract_competitors(research),
                _extract_trends(research),
                round(confidence, 1),
            ),
        )
        conn.commit()


def get_similar_runs(company: str, limit: int = 2) -> list[dict]:
    """
    Return past runs whose company_input shares at least one significant
    word with the current company input, newest first.
    """
    query_words = _significant_words(company)
    if not query_words:
        return []

    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM runs ORDER BY timestamp DESC"
        ).fetchall()

    results = []
    for row in rows:
        past_words = _significant_words(row["company_input"])
        if query_words & past_words:
            results.append(dict(row))

    return results[:limit]


def format_memory_context(runs: list[dict]) -> str:
    """Format past run records as a concise context block for the researcher."""
    if not runs:
        return ""

    lines = ["PAST SIMILAR ANALYSES (from memory):"]
    for r in runs:
        lines.append(
            f"  [{r['timestamp']}] Company: {r['company_input']}"
            f" | Industry: {r['industry_guess']}"
            f" | Confidence: {r['confidence_score']}/100"
        )
        lines.append(f"    Competitors: {r['competitors_found']}")
        lines.append(f"    Trends: {r['market_trends']}")

    return "\n".join(lines)
