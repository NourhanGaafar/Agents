import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from crewai import Crew, Process
from agents.researcher import build_researcher
from agents.analyst import build_analyst
from agents.audience import build_audience
from agents.content import build_content
from agents.strategist import build_strategist
from tasks.task_definitions import (
    research_task,
    analyst_task,
    audience_task,
    content_task,
    strategist_task,
)
from tools.confidence_scorer import generate_confidence_report
from tools.memory_store import get_similar_runs, save_run, format_memory_context
from export_pdf import export_strategy_pdf

# ── Change this to test a different product ──────────────────────────────────
COMPANY_INPUT = "a productivity app for university students"
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def _run(agents, tasks, label: str) -> str:
    print(f"\n{'='*60}")
    print(f"  Running: {label}")
    print(f"{'='*60}\n")
    crew = Crew(agents=agents, tasks=tasks, process=Process.sequential, verbose=True)
    result = str(crew.kickoff())
    return result


def _save(filename: str, text: str) -> None:
    path = OUTPUT_DIR / filename
    path.write_text(text, encoding="utf-8")
    print(f"[Saved] {path}")


def run_pipeline() -> None:
    saved = {}

    # ── Memory: surface past similar analyses ─────────────────────────────────
    past_runs = get_similar_runs(COMPANY_INPUT)
    memory_context = ""
    if past_runs:
        label = "analysis" if len(past_runs) == 1 else "analyses"
        print(f"\n[Memory] Found {len(past_runs)} similar past {label} — injecting as context")
        memory_context = format_memory_context(past_runs)
    else:
        print("\n[Memory] No similar past analyses found — starting fresh")

    # ── Agent 1: Researcher ───────────────────────────────────────────────────
    researcher = build_researcher()
    r_task     = research_task(COMPANY_INPUT, memory_context=memory_context)
    saved["research"] = _run([researcher], [r_task], "Agent 1 — Researcher")
    _save("research_result.txt", saved["research"])

    # ── Agent 2: Analyst ──────────────────────────────────────────────────────
    a_task = analyst_task(saved["research"])
    saved["analyst"] = _run([build_analyst()], [a_task], "Agent 2 — Analyst")
    _save("analyst_result.txt", saved["analyst"])

    # ── Agent 3: Audience ─────────────────────────────────────────────────────
    au_task = audience_task(saved["analyst"])
    saved["audience"] = _run([build_audience()], [au_task], "Agent 3 — Audience")
    _save("audience_result.txt", saved["audience"])

    # ── Agent 4: Content ──────────────────────────────────────────────────────
    c_task = content_task(saved["audience"])
    saved["content"] = _run([build_content()], [c_task], "Agent 4 — Content")
    _save("content_result.txt", saved["content"])

    # ── Agent 5: Strategist ───────────────────────────────────────────────────
    # Hard caps match test_strategist.py — keeps total under num_ctx=2048
    combined = (
        "RESEARCH:\n"  + saved["research"][:250]  + "\n\n"
        "ANALYSIS:\n"  + saved["analyst"][:350]   + "\n\n"
        "PERSONAS:\n"  + saved["audience"][:300]  + "\n\n"
        "CONTENT:\n"   + saved["content"][:300]
    )
    s_task = strategist_task(combined)
    saved["strategy"] = _run([build_strategist()], [s_task], "Agent 5 — Strategist")
    _save("strategy_result.txt", saved["strategy"])

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  PIPELINE COMPLETE — All 5 outputs saved:")
    print("="*60)
    for name, filename in [
        ("Researcher",  "research_result.txt"),
        ("Analyst",     "analyst_result.txt"),
        ("Audience",    "audience_result.txt"),
        ("Content",     "content_result.txt"),
        ("Strategist",  "strategy_result.txt"),
    ]:
        path = OUTPUT_DIR / filename
        size = path.stat().st_size if path.exists() else 0
        print(f"  ✓ {name:<12} → output/{filename}  ({size} bytes)")
    print("="*60 + "\n")

    # ── Confidence scoring ────────────────────────────────────────────────────
    confidence_report = generate_confidence_report()
    print("\n" + "=" * 60)
    print(confidence_report)
    print("=" * 60 + "\n")

    report_path = OUTPUT_DIR / "confidence_report.txt"
    report_path.write_text(confidence_report, encoding="utf-8")
    print(f"[Saved] {report_path}")

    # ── Memory: persist this run ──────────────────────────────────────────────
    import re as _re
    m = _re.search(r"Overall Pipeline:\s+(\d+)/100", confidence_report)
    overall_score = float(m.group(1)) if m else 0.0
    save_run(COMPANY_INPUT, saved["research"], overall_score)
    print(f"[Memory] Run saved to output/memory.db  (score: {overall_score}/100)")

    # ── PDF export ────────────────────────────────────────────────────────────
    pdf_path = export_strategy_pdf(COMPANY_INPUT)
    print(f"[PDF]    Exported to {pdf_path}")


if __name__ == "__main__":
    run_pipeline()
