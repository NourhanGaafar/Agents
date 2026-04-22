import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from crewai import Crew, Process
from agents.audience import build_audience
from tasks.task_definitions import audience_task

ANALYST_FILE = Path(__file__).parent / "output" / "analyst_result.txt"
OUTPUT_FILE = Path(__file__).parent / "output" / "audience_result.txt"


def run_audience() -> str:
    if not ANALYST_FILE.exists():
        print(f"[ERROR] {ANALYST_FILE} not found. Run test_analyst.py first.")
        sys.exit(1)

    analyst_context = ANALYST_FILE.read_text(encoding="utf-8").strip()
    print(f"\n=== Loaded analyst output ({len(analyst_context)} chars) ===\n")
    print(analyst_context)
    print("\n=== Running Audience Agent ===\n")

    audience = build_audience()
    task = audience_task(analyst_context)

    crew = Crew(
        agents=[audience],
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
    result = run_audience()
    print("\n=== AUDIENCE RESULT ===")
    print(result)
