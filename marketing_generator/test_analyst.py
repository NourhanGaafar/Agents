import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from crewai import Crew, Process
from agents.analyst import build_analyst
from tasks.task_definitions import analyst_task

RESEARCH_FILE = Path(__file__).parent / "output" / "research_result.txt"
OUTPUT_FILE = Path(__file__).parent / "output" / "analyst_result.txt"


def run_analyst() -> str:
    if not RESEARCH_FILE.exists():
        print(f"[ERROR] {RESEARCH_FILE} not found. Run crew.py first.")
        sys.exit(1)

    research_context = RESEARCH_FILE.read_text(encoding="utf-8").strip()
    print(f"\n=== Loaded research ({len(research_context)} chars) ===\n")
    print(research_context)
    print("\n=== Running Analyst Agent ===\n")

    analyst = build_analyst()
    task = analyst_task(research_context)

    crew = Crew(
        agents=[analyst],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()
    output_text = str(result)

    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    OUTPUT_FILE.write_text(output_text, encoding="utf-8")
    print(f"\n[Saved to {OUTPUT_FILE}]")

    return output_text


if __name__ == "__main__":
    result = run_analyst()
    print("\n=== ANALYST RESULT ===")
    print(result)
