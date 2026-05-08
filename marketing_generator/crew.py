import sys
import os
from pathlib import Path

# Make sure local packages resolve correctly
sys.path.insert(0, str(Path(__file__).parent))

from crewai import Crew, Process
from crewai import LLM
from agents.researcher import build_researcher
from tasks.task_definitions import research_task
from tools.search_tool import web_search


def run_researcher(company_input: str) -> str:
    print("[Scraping web before agent run — phi3 will reason over text, not call tools]")
    query = f"top competitors market trends {company_input} 2024"
    scraped = web_search.run(query)
    # Keep context short so phi3 doesn't time out on a huge prompt
    scraped = scraped[:1500].strip()
    # Strip non-ASCII chars to prevent Windows cp1252 encoding errors in crewai's printer
    scraped = scraped.encode("ascii", errors="ignore").decode("ascii")

    researcher = build_researcher()
    task = research_task(company_input, scraped)

    crew = Crew(
        agents=[researcher],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()
    output_text = str(result)

    output_path = Path(__file__).parent / "output" / "research_result.txt"
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(output_text, encoding="utf-8")
    print(f"\n[Saved to {output_path}]")

    return output_text


if __name__ == "__main__":
    company = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "a productivity app for university students"
    )
    print(f"\n=== Running Researcher for: {company} ===\n")
    result = run_researcher(company)
    print("\n=== FINAL RESULT ===")
    print(result)
