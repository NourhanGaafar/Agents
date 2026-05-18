from pathlib import Path
from crewai import Agent, LLM
from tools.content_evaluator import evaluate_content

llm = LLM(
    model="ollama/phi3:latest",
    base_url="http://localhost:11434",
    max_tokens=400,
    timeout=600,
)

OUTPUT_DIR = Path(__file__).parent.parent / "output"


def evaluate_and_save(content_text: str) -> str:
    """
    Run sentiment + keyword-density evaluation on phi3's content output.
    Saves the quality report to output/content_quality_report.txt.
    Returns the report string so the caller can append it to content_result.txt.
    """
    keywords_file = str(OUTPUT_DIR / "keywords.txt")
    report_body = evaluate_content(content_text, keywords_file=keywords_file)

    report = "\n\n" + "=" * 50 + "\n" + report_body + "\n" + "=" * 50

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "content_quality_report.txt").write_text(report_body, encoding="utf-8")

    return report


def build_content() -> Agent:
    return Agent(
        role="Creative Marketing Copywriter",
        goal="Generate creative marketing content based on audience personas.",
        backstory="You are a sharp copywriter who crafts punchy slogans, ads, and hooks. You write for real people, not generic audiences.",
        tools=[],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=1,
    )
