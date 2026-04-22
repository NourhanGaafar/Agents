from crewai import Agent, LLM

llm = LLM(
    model="ollama/phi3:latest",
    base_url="http://localhost:11434",
    timeout=1800,
    num_ctx=2048,
    max_tokens=500,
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
