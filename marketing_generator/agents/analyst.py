from crewai import Agent, LLM

llm = LLM(
    model="ollama/phi3:latest",
    base_url="http://localhost:11434",
    timeout=1800,
    num_ctx=1024,
    max_tokens=400,
)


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
