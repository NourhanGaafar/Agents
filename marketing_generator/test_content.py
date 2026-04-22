import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from crewai import Crew, Process
from agents.content import build_content
from tasks.task_definitions import content_task

AUDIENCE_FILE = Path(__file__).parent / "output" / "audience_result.txt"
OUTPUT_FILE = Path(__file__).parent / "output" / "content_result.txt"


def run_content() -> str:
    if not AUDIENCE_FILE.exists():
        print(f"[ERROR] {AUDIENCE_FILE} not found. Run test_audience.py first.")
        sys.exit(1)

    audience_context = AUDIENCE_FILE.read_text(encoding="utf-8").strip()
    print(f"\n=== Loaded audience output ({len(audience_context)} chars) ===\n")
    print(audience_context)
    print("\n=== Running Content Agent ===\n")

    content = build_content()
    task = content_task(audience_context)

    crew = Crew(
        agents=[content],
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
    result = run_content()
    print("\n=== CONTENT RESULT ===")
    print(result)
