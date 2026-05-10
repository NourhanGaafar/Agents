"""
Confidence scoring for each agent's output.
Pure regex / string matching — no LLM or external calls required.
"""

import re
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "output"

_TREND_WORDS = {
    "growing", "increasing", "trend", "adoption", "forecast",
    "projected", "emerging", "surge", "growth", "rising",
    "demand", "shift", "billion", "million", "cagr",
}


def _label(score: int) -> str:
    if score >= 75:
        return "High"
    if score >= 50:
        return "Medium"
    return "Low"


# ── Agent 1: Research ─────────────────────────────────────────────────────────

def score_research(text: str) -> dict:
    """
    Score: competitors (30) + market numbers (20) + trend keywords (30) + news items (20)
    """
    lower = text.lower()

    # Competitors: count [Name N] tags or proper-noun bullet lines
    name_tags = len(re.findall(r"\[name\s*\d+\]", lower))
    competitor_bullets = len(re.findall(
        r"(?m)^[\s\-*•]+[A-Z][a-zA-Z].*?[-–—:]",
        text
    ))
    n_competitors = min(max(name_tags, competitor_bullets), 5)
    competitor_pts = 30 if n_competitors >= 3 else (20 if n_competitors == 2 else (10 if n_competitors == 1 else 0))

    # Market size: digits followed by scale/unit words
    has_market_numbers = bool(re.search(
        r"\b\d[\d,\.]*\s*(?:billion|million|trillion|%|percent|usd|\$)",
        lower
    ))
    market_pts = 20 if has_market_numbers else 0

    # Trend keywords
    words = set(re.findall(r"\b\w+\b", lower))
    trend_hits = len(words & _TREND_WORDS)
    trend_pts = min(trend_hits * 10, 30)

    # News items: look for a news section with bullets, or news-signal verbs
    news_section = re.search(r"recent news.*?(?=\n\n|\Z)", lower, re.DOTALL)
    if news_section:
        n_news = len(re.findall(r"[-•*]\s+\S", news_section.group()))
    else:
        n_news = len(re.findall(
            r"\b(?:announced|launches|released|acquired|partnership|reported)\b", lower
        ))
    news_pts = 20 if n_news >= 2 else (10 if n_news == 1 else 0)

    score = competitor_pts + market_pts + trend_pts + news_pts
    return {
        "score": score,
        "breakdown": {
            "competitors_found": n_competitors,
            "competitor_pts": competitor_pts,
            "has_market_numbers": has_market_numbers,
            "market_pts": market_pts,
            "trend_keyword_hits": trend_hits,
            "trend_pts": trend_pts,
            "news_items": n_news,
            "news_pts": news_pts,
        },
        "label": _label(score),
    }


# ── Agent 2: Analysis ─────────────────────────────────────────────────────────

def score_analysis(text: str) -> dict:
    """
    Score: SWOT sections (40) + market gaps (30) + strategic opportunities (30)
    """
    lower = text.lower()

    # SWOT: 10 pts per section found
    swot_keys = {"strengths", "weaknesses", "opportunities", "threats"}
    swot_found = {k for k in swot_keys if re.search(rf"\b{k}\b\s*:", lower)}
    swot_pts = len(swot_found) * 10

    # Market gaps: "Gap N:" patterns or bullets under MARKET GAPS header
    gap_count = len(re.findall(r"\bgap\s*\d+\s*:", lower))
    if gap_count == 0:
        gaps_section = re.search(r"market gaps?.*?(?=\n\n[A-Z]|\Z)", lower, re.DOTALL)
        if gaps_section:
            gap_count = len(re.findall(r"[-•*]\s+\S", gaps_section.group()))
    gap_pts = 30 if gap_count >= 3 else (20 if gap_count == 2 else (10 if gap_count == 1 else 0))

    # Strategic opportunities: bullets under that section
    opp_section = re.search(r"strategic opportunit.*?(?=\n\n[A-Z]|\Z)", lower, re.DOTALL)
    n_opp = len(re.findall(r"[-•*]\s+\S", opp_section.group())) if opp_section else 0
    opp_pts = 30 if n_opp >= 2 else (15 if n_opp == 1 else 0)

    score = swot_pts + gap_pts + opp_pts
    return {
        "score": score,
        "breakdown": {
            "swot_sections_found": sorted(swot_found),
            "swot_pts": swot_pts,
            "market_gaps": gap_count,
            "gap_pts": gap_pts,
            "strategic_opportunities": n_opp,
            "opp_pts": opp_pts,
        },
        "label": _label(score),
    }


# ── Agent 3: Audience ─────────────────────────────────────────────────────────

_PERSONA_FIELDS = [
    "name", "age", "profession", "goals",
    "pain points", "preferred channels", "buying triggers",
]


def _count_persona_fields(block: str) -> int:
    block_lower = block.lower()
    return sum(1 for f in _PERSONA_FIELDS if f in block_lower)


def score_audience(text: str) -> dict:
    """
    Score: persona presence (20) + field completeness per persona (40 each)
    """
    lower = text.lower()

    p1_present = bool(re.search(r"\bpersona\s*1\b", lower))
    p2_present = bool(re.search(r"\bpersona\s*2\b", lower))
    presence_pts = (10 if p1_present else 0) + (10 if p2_present else 0)

    # Split on persona headers to get each persona's text block
    parts = re.split(r"(?i)persona\s*[12]", text)
    p1_block = parts[1] if len(parts) > 1 else ""
    p2_block = parts[2] if len(parts) > 2 else ""

    p1_fields = _count_persona_fields(p1_block)
    p2_fields = _count_persona_fields(p2_block)
    total_fields = len(_PERSONA_FIELDS)

    p1_pts = round(p1_fields / total_fields * 40)
    p2_pts = round(p2_fields / total_fields * 40)

    score = presence_pts + p1_pts + p2_pts
    return {
        "score": score,
        "breakdown": {
            "persona_1_present": p1_present,
            "persona_2_present": p2_present,
            "presence_pts": presence_pts,
            "persona_1_fields": p1_fields,
            "persona_1_pts": p1_pts,
            "persona_2_fields": p2_fields,
            "persona_2_pts": p2_pts,
        },
        "label": _label(score),
    }


# ── Agent 4: Content ──────────────────────────────────────────────────────────

def score_content(text: str) -> dict:
    """
    Score: slogans (25) + ad copy sections (25) + hooks (25) + subject lines (25)
    """
    lower = text.lower()

    # Slogans: structured "Slogan N:" labels or quoted short phrases as fallback
    n_slogans = len(re.findall(r"\bslogan\s*\d+\s*:", lower))
    if n_slogans == 0:
        n_slogans = len(re.findall(r'"[^"]{5,60}"', text))
    slogan_pts = 25 if n_slogans >= 3 else (17 if n_slogans == 2 else (8 if n_slogans == 1 else 0))

    # Ad copy: check for both social and email ad sections
    has_social_ad = bool(re.search(r"\bsocial media ad\b|\bad copy\b", lower))
    has_email_ad  = bool(re.search(r"\bemail ad\b|\bemail copy\b", lower))
    ad_pts = 25 if (has_social_ad and has_email_ad) else (12 if (has_social_ad or has_email_ad) else 0)

    # Hooks: structured "Hook N:" labels or presence of hooks section/keyword
    n_hooks = len(re.findall(r"\bhook\s*\d+\s*:", lower))
    if n_hooks == 0 and re.search(r"\bsocial media hooks?\b|\bhook\b", lower):
        n_hooks = 1
    hook_pts = 25 if n_hooks >= 2 else (12 if n_hooks == 1 else 0)

    # Subject lines: structured "Subject N:" labels or presence of subject line text
    n_subjects = len(re.findall(r"\bsubject\s*\d+\s*:", lower))
    if n_subjects == 0 and re.search(r"\bemail subject\b|\bsubject lines?\b", lower):
        n_subjects = 1
    subject_pts = 25 if n_subjects >= 2 else (12 if n_subjects == 1 else 0)

    score = slogan_pts + ad_pts + hook_pts + subject_pts
    return {
        "score": score,
        "breakdown": {
            "slogans_found": n_slogans,
            "slogan_pts": slogan_pts,
            "has_social_ad": has_social_ad,
            "has_email_ad": has_email_ad,
            "ad_pts": ad_pts,
            "hooks_found": n_hooks,
            "hook_pts": hook_pts,
            "subject_lines_found": n_subjects,
            "subject_pts": subject_pts,
        },
        "label": _label(score),
    }


# ── Agent 5: Strategy ─────────────────────────────────────────────────────────

_STRATEGY_SECTIONS = [
    "executive summary",
    "audience profiles",
    "competitive position",
    "channel plan",
    "content strategy",
    "kpis",
    "90-day action plan",
]


def score_strategy(text: str) -> dict:
    """
    Score: required sections (70) + KPIs with numbers (15) + 90-day day ranges (15)
    """
    lower = text.lower()

    # Required sections: 10 pts each
    sections_found  = [s for s in _STRATEGY_SECTIONS if s in lower]
    sections_missing = [s for s in _STRATEGY_SECTIONS if s not in lower]
    section_pts = len(sections_found) * 10

    # KPIs with numbers: any digit in or near the KPIs section
    kpi_match = re.search(r"kpi.*?(?=\n\n[A-Z]|\Z)", lower, re.DOTALL)
    has_kpi_numbers = bool(re.search(r"\d", kpi_match.group())) if kpi_match else bool(
        re.search(r"kpi.*?\d", lower, re.DOTALL)
    )
    kpi_pts = 15 if has_kpi_numbers else 0

    # 90-day plan day ranges: 5 pts per range found
    day_ranges = {
        "days_1_30":  bool(re.search(r"days?\s*1[-–]\s*30",  lower)),
        "days_31_60": bool(re.search(r"days?\s*31[-–]\s*60", lower)),
        "days_61_90": bool(re.search(r"days?\s*61[-–]\s*90", lower)),
    }
    day_pts = sum(5 for v in day_ranges.values() if v)

    score = section_pts + kpi_pts + day_pts
    return {
        "score": score,
        "breakdown": {
            "sections_found": sections_found,
            "sections_missing": sections_missing,
            "section_pts": section_pts,
            "has_kpi_numbers": has_kpi_numbers,
            "kpi_pts": kpi_pts,
            "day_ranges": day_ranges,
            "day_pts": day_pts,
        },
        "label": _label(score),
    }


# ── Pipeline report ───────────────────────────────────────────────────────────

def generate_confidence_report() -> str:
    """
    Read all 5 output files, score each one, and return a formatted summary report.
    Missing files are scored 0/100 — N/A.
    """
    agents = [
        ("research", "research_result.txt",  score_research),
        ("analysis", "analyst_result.txt",   score_analysis),
        ("audience", "audience_result.txt",  score_audience),
        ("content",  "content_result.txt",   score_content),
        ("strategy", "strategy_result.txt",  score_strategy),
    ]

    results = {}
    for key, filename, scorer in agents:
        path = OUTPUT_DIR / filename
        if path.exists():
            results[key] = scorer(path.read_text(encoding="utf-8"))
        else:
            results[key] = {"score": 0, "label": "N/A"}

    scores = [r["score"] for r in results.values()]
    overall = round(sum(scores) / len(scores))

    lines = [
        "PIPELINE CONFIDENCE REPORT",
        f"  Agent 1 Research:  {results['research']['score']:>3}/100 - {results['research']['label']}",
        f"  Agent 2 Analysis:  {results['analysis']['score']:>3}/100 - {results['analysis']['label']}",
        f"  Agent 3 Audience:  {results['audience']['score']:>3}/100 - {results['audience']['label']}",
        f"  Agent 4 Content:   {results['content']['score']:>3}/100 - {results['content']['label']}",
        f"  Agent 5 Strategy:  {results['strategy']['score']:>3}/100 - {results['strategy']['label']}",
        f"  {'-' * 38}",
        f"  Overall Pipeline:  {overall:>3}/100 - {_label(overall)}",
    ]
    return "\n".join(lines)
