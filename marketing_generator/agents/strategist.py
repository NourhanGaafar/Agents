from crewai import Agent, LLM

llm = LLM(
    model="ollama/phi3:latest",
    base_url="http://localhost:11434",
    max_tokens=400,
    timeout=600,
)


def build_strategist() -> Agent:
    return Agent(
        role="Senior Marketing Strategist",
        goal="Synthesize research, analysis, personas, and content into a complete marketing strategy.",
        backstory="You are a senior strategist who turns raw insights into actionable marketing plans. You write clearly and concisely.",
        tools=[],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=1,
    )
