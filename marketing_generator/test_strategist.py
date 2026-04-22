import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from crewai import Crew, Process
from agents.strategist import build_strategist
from tasks.task_definitions import strategist_task

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "strategy_result.txt"

# Aggressive limits so total context fits inside num_ctx=2048.
# phi3 timed out at 600s with the old limits (600+900+900+900 = 3300 chars).
# New total: ~1200 chars = ~300 tokens, leaving room for task prompt + output.
_LIMITS = {
    "research_result.txt": 250,
    "analyst_result.txt":  350,
    "audience_result.txt": 300,
    "content_result.txt":  300,
}


def _load(filename: str) -> str:
    path = OUTPUT_DIR / filename
    if not path.exists():
        print(f"[ERROR] {path} not found. Run the previous test scripts first.")
        sys.exit(1)
    text = path.read_text(encoding="utf-8").strip()
    limit = _LIMITS[filename]
    return text[:limit] if len(text) > limit else text


def run_strategist() -> str:
    research = _load("research_result.txt")
    analyst  = _load("analyst_result.txt")
    audience = _load("audience_result.txt")
    content  = _load("content_result.txt")

    combined = (
        "RESEARCH:\n"  + research  + "\n\n"
        "ANALYSIS:\n"  + analyst   + "\n\n"
        "PERSONAS:\n"  + audience  + "\n\n"
        "CONTENT:\n"   + content
    )

    print(f"\n=== Combined context ({len(combined)} chars) ===\n")
    print(combined)
    print("\n=== Running Strategist Agent ===\n")

    strategist = build_strategist()
    task = strategist_task(combined)

    crew = Crew(
        agents=[strategist],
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
    result = run_strategist()
    print("\n=== STRATEGY RESULT ===")
    print(result)
