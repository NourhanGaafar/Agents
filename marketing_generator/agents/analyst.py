from pathlib import Path
from crewai import Agent, LLM
from tools.text_classifier import classify_text, format_classified

llm = LLM(
    model="ollama/phi3:latest",
    base_url="http://localhost:11434",
)

OUTPUT_DIR = Path(__file__).parent.parent / "output"


def prepare_context(research_context: str) -> str:
    """
    Classify the raw research text, save the classified version to disk,
    and return a combined string (classified block + original research)
    ready to be injected into the analyst task description.
    """
    classified = classify_text(research_context)

    formatted = format_classified(classified)

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "classified_research.txt").write_text(formatted, encoding="utf-8")

    # Combine: pre-classified block first so phi3 sees the structure early,
    # then the original research for full context.
    return f"{formatted}\n\n=== ORIGINAL RESEARCH ===\n{research_context}"


def build_analyst() -> Agent:
    return Agent(
        role="Competitive Intelligence Analyst",
        goal="Analyze market research and extract a structured SWOT, market gaps, competitor weaknesses, and strategic opportunities.",
        backstory="You are a sharp business analyst. You read raw research and output clean structured insights.",
        tools=[],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=1,
    )
