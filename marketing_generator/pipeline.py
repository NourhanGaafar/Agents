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

    # ── Agent 1: Researcher ───────────────────────────────────────────────────
    researcher = build_researcher()
    r_task     = research_task(COMPANY_INPUT)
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


if __name__ == "__main__":
    run_pipeline()
