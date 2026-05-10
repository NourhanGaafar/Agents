"""
PDF export for the marketing strategy pipeline.
Requires: pip install reportlab
"""

import json
import re
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate, Frame, HRFlowable, NextPageTemplate,
    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle,
)

OUTPUT_DIR = Path(__file__).parent / "output"
PAGE_W, PAGE_H = A4
MARGIN = inch


# ── Styles ────────────────────────────────────────────────────────────────────

def _styles() -> dict:
    return {
        "cover_title": ParagraphStyle(
            "cover_title",
            fontName="Helvetica-Bold", fontSize=28,
            textColor=colors.HexColor("#1a1a2e"),
            alignment=TA_CENTER, spaceAfter=10,
        ),
        "cover_sub": ParagraphStyle(
            "cover_sub",
            fontName="Helvetica", fontSize=17,
            textColor=colors.HexColor("#333366"),
            alignment=TA_CENTER, spaceAfter=8,
        ),
        "cover_meta": ParagraphStyle(
            "cover_meta",
            fontName="Helvetica", fontSize=11,
            textColor=colors.grey,
            alignment=TA_CENTER, spaceAfter=6,
        ),
        "section": ParagraphStyle(
            "section",
            fontName="Helvetica-Bold", fontSize=14,
            textColor=colors.HexColor("#1a1a2e"),
            spaceBefore=12, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body",
            fontName="Helvetica", fontSize=10,
            leading=15, spaceAfter=4,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            fontName="Helvetica", fontSize=10,
            leading=15, leftIndent=18, spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "caption",
            fontName="Helvetica", fontSize=9,
            textColor=colors.grey, spaceAfter=4,
        ),
        "appendix_title": ParagraphStyle(
            "appendix_title",
            fontName="Helvetica-Bold", fontSize=12,
            textColor=colors.HexColor("#1a1a2e"),
            spaceBefore=8, spaceAfter=6,
        ),
        "mono": ParagraphStyle(
            "mono",
            fontName="Courier", fontSize=9,
            leading=13, spaceAfter=2,
        ),
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe(text: str) -> str:
    """Replace characters not in latin-1 so ReportLab's Helvetica doesn't crash."""
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _score_color(score: int) -> colors.Color:
    if score >= 75:
        return colors.HexColor("#27ae60")   # green
    if score >= 50:
        return colors.HexColor("#e67e22")   # amber
    return colors.HexColor("#e74c3c")       # red


def _score_label(score: int) -> str:
    if score >= 75:
        return "High"
    if score >= 50:
        return "Medium"
    return "Low"


def _read(filename: str) -> str:
    p = OUTPUT_DIR / filename
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _parse_confidence(text: str) -> tuple[list[dict], int]:
    """
    Parse confidence_report.txt into agent rows and overall score.
    Returns: ([{name, score, label}, ...], overall_int)
    """
    agents, overall = [], 0
    for line in text.splitlines():
        m = re.match(r"\s+Agent \d+ (\w+):\s+(\d+)/100 - (\w+)", line)
        if m:
            agents.append({
                "name": m.group(1),
                "score": int(m.group(2)),
                "label": m.group(3),
            })
        m2 = re.search(r"Overall Pipeline:\s+(\d+)/100", line)
        if m2:
            overall = int(m2.group(1))
    return agents, overall


def _load_entities() -> dict:
    """Load entities.json, filtering out scraped garbage (non-ASCII, UI labels)."""
    path = OUTPUT_DIR / "entities.json"
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    cleaned = {}
    for key, values in raw.items():
        cleaned[key] = [
            v for v in (values or [])
            if isinstance(v, str)
            and v.replace(" ", "").isascii()
            and 2 <= len(v) <= 30
            and re.match(r"^[A-Za-z]", v)
        ]
    return cleaned


def _load_keywords(n: int = 12) -> list[str]:
    """Load keywords.txt, filtering out scraped garbage (same rule as content_evaluator)."""
    path = OUTPUT_DIR / "keywords.txt"
    if not path.exists():
        return []
    results = []
    for word in path.read_text(encoding="utf-8").splitlines():
        word = word.strip()
        if len(word) >= 3 and word.isascii() and re.match(r"^[a-zA-Z]", word):
            results.append(word)
            if len(results) >= n:
                break
    return results


# ── Strategy text parser ──────────────────────────────────────────────────────

# Matches lines like "Executive Summary:" or "CHANNEL PLAN:" at the start of a line.
# Header must be ≤ 5 words, all title-case or ALL CAPS, followed by colon.
_HEADER_RE = re.compile(
    r"^([A-Z][A-Za-z0-9\-\s]{2,50}?):\s*(.*)"
)


def _looks_like_header(candidate: str) -> bool:
    """True if the text before the colon looks like a section title."""
    words = candidate.strip().split()
    if not words or len(words) > 6:
        return False
    # Accept if ALL CAPS or if every word is title-case / short connective
    all_caps = candidate == candidate.upper()
    title_case = all(w[0].isupper() or len(w) <= 3 for w in words if w)
    return all_caps or title_case


def _strategy_flowables(text: str, st: dict) -> list:
    """Convert strategy plain text into a list of Platypus flowables."""
    flowables = []
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()

    for raw in lines:
        stripped = raw.strip()

        if not stripped:
            flowables.append(Spacer(1, 5))
            continue

        if stripped.startswith("- ") or stripped.startswith("* "):
            content = _safe(stripped[2:].strip())
            flowables.append(Paragraph(f"• {content}", st["bullet"]))
            continue

        m = _HEADER_RE.match(stripped)
        if m and _looks_like_header(m.group(1)):
            header = _safe(m.group(1).strip())
            rest   = m.group(2).strip()
            flowables.append(Paragraph(header, st["section"]))
            if rest:
                flowables.append(Paragraph(_safe(rest), st["body"]))
        else:
            flowables.append(Paragraph(_safe(stripped), st["body"]))

    return flowables


# ── Page callbacks ────────────────────────────────────────────────────────────

def _on_cover(canvas, doc):
    pass  # no page number on cover


def _on_content(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(colors.grey)
    canvas.drawCentredString(PAGE_W / 2.0, 0.55 * inch, f"— {doc.page} —")
    canvas.restoreState()


# ── Main export ───────────────────────────────────────────────────────────────

def export_strategy_pdf(company_name: str) -> str:
    """
    Generate output/marketing_strategy.pdf.
    Returns the absolute path of the created file.
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    pdf_path = str(OUTPUT_DIR / "marketing_strategy.pdf")
    st = _styles()

    # Load all source data
    strategy_text = _read("strategy_result.txt")
    conf_text     = _read("confidence_report.txt")
    quality_text  = _read("content_quality_report.txt")
    agents, overall_score = _parse_confidence(conf_text) if conf_text else ([], 0)
    entities  = _load_entities()
    keywords  = _load_keywords()

    # Two page templates: cover (no footer) and main (page numbers)
    frame = Frame(MARGIN, MARGIN, PAGE_W - 2 * MARGIN, PAGE_H - 2 * MARGIN, id="main")
    doc = BaseDocTemplate(
        pdf_path,
        pagesize=A4,
        pageTemplates=[
            PageTemplate(id="cover",   frames=[frame], onPage=_on_cover),
            PageTemplate(id="content", frames=[frame], onPage=_on_content),
        ],
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN,  bottomMargin=MARGIN,
    )

    story = []

    # ── PAGE 1: Cover ─────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.8 * inch))
    story.append(Paragraph("Marketing Strategy Report", st["cover_title"]))
    story.append(HRFlowable(
        width="55%", thickness=2,
        color=colors.HexColor("#333366"), hAlign="CENTER",
    ))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(_safe(company_name), st["cover_sub"]))
    story.append(Spacer(1, 0.12 * inch))
    story.append(Paragraph(
        f"Generated: {date.today().strftime('%B %d, %Y')}",
        st["cover_meta"],
    ))

    # Confidence badge
    if overall_score:
        badge_label = _score_label(overall_score)
        badge_color = _score_color(overall_score)
        badge_text  = f"Overall Confidence: {overall_score}/100  ({badge_label})"
        badge_inner = Table(
            [[Paragraph(badge_text, ParagraphStyle(
                "badge_text",
                fontName="Helvetica-Bold", fontSize=12,
                textColor=colors.white, alignment=TA_CENTER,
            ))]],
            colWidths=[3.2 * inch],
        )
        badge_inner.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, -1), badge_color),
            ("TOPPADDING",    (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ("LEFTPADDING",   (0, 0), (-1, -1), 12),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 12),
        ]))
        badge_inner.hAlign = "CENTER"
        story.append(Spacer(1, 0.4 * inch))
        story.append(badge_inner)

    story.append(NextPageTemplate("content"))
    story.append(PageBreak())

    # ── PAGE 2: Pipeline Summary ──────────────────────────────────────────────
    story.append(Paragraph("Pipeline Summary", st["section"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cccccc")))
    story.append(Spacer(1, 0.1 * inch))

    # Agent scores table
    if agents:
        display_names = ["Research", "Analysis", "Audience", "Content", "Strategy"]
        header_row = [
            Paragraph("<b>Agent</b>",  st["body"]),
            Paragraph("<b>Score</b>",  st["body"]),
            Paragraph("<b>Rating</b>", st["body"]),
        ]
        col_widths = [
            (PAGE_W - 2 * MARGIN) * 0.50,
            (PAGE_W - 2 * MARGIN) * 0.25,
            (PAGE_W - 2 * MARGIN) * 0.25,
        ]
        table_data = [header_row]
        tbl_style  = [
            ("BACKGROUND",    (0, 0), (-1, 0),  colors.HexColor("#1a1a2e")),
            ("TEXTCOLOR",     (0, 0), (-1, 0),  colors.white),
            ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 10),
            ("ALIGN",         (1, 0), (-1, -1), "CENTER"),
            ("ALIGN",         (0, 0), (0, -1),  "LEFT"),
            ("GRID",          (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
            ("TOPPADDING",    (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ]
        for i, row in enumerate(agents, start=1):
            name  = display_names[i - 1] if i - 1 < len(display_names) else row["name"]
            bg    = colors.white if i % 2 == 1 else colors.HexColor("#f7f7f7")
            score_color = _score_color(row["score"])
            table_data.append([
                name,
                f"{row['score']}/100",
                Paragraph(
                    f"<font color='#{score_color.hexval()[2:]}'><b>{row['label']}</b></font>",
                    st["body"],
                ),
            ])
            tbl_style.append(("BACKGROUND", (0, i), (-1, i), bg))

        tbl = Table(table_data, colWidths=col_widths)
        tbl.setStyle(TableStyle(tbl_style))
        story.append(tbl)
        story.append(Spacer(1, 0.3 * inch))

    # Entities section
    story.append(Paragraph("Extracted Entities", st["section"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cccccc")))
    story.append(Spacer(1, 0.06 * inch))
    entity_labels = {
        "competitors": "Competitors",
        "locations":   "Locations",
        "money":       "Financials",
        "products":    "Products",
        "dates":       "Dates",
    }
    has_any = False
    for key, label in entity_labels.items():
        items = entities.get(key, [])
        if items:
            has_any = True
            story.append(Paragraph(
                f"<b>{label}:</b> {_safe(', '.join(items))}",
                st["body"],
            ))
    if not has_any:
        story.append(Paragraph("No clean entity data available.", st["caption"]))

    story.append(Spacer(1, 0.25 * inch))

    # Keywords section
    story.append(Paragraph("Top Keywords", st["section"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cccccc")))
    story.append(Spacer(1, 0.06 * inch))
    if keywords:
        story.append(Paragraph(_safe(",  ".join(keywords)), st["body"]))
    else:
        story.append(Paragraph("No keyword data available.", st["caption"]))

    story.append(PageBreak())

    # ── Strategy Content pages ────────────────────────────────────────────────
    story.append(Paragraph("Marketing Strategy", st["section"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cccccc")))
    story.append(Spacer(1, 0.1 * inch))

    if strategy_text:
        story.extend(_strategy_flowables(strategy_text, st))
    else:
        story.append(Paragraph(
            "strategy_result.txt not found — run pipeline.py first.",
            st["caption"],
        ))

    # ── Appendix: Content Quality Report ─────────────────────────────────────
    if quality_text:
        story.append(PageBreak())
        story.append(Paragraph("Appendix: Content Quality Report", st["appendix_title"]))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cccccc")))
        story.append(Spacer(1, 0.1 * inch))
        for line in quality_text.splitlines():
            stripped = line.strip()
            if stripped:
                story.append(Paragraph(_safe(stripped), st["mono"]))

    doc.build(story)
    return pdf_path
