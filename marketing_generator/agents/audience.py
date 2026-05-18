from crewai import Agent, LLM

llm = LLM(
    model="ollama/phi3:latest",
    base_url="http://localhost:11434",
    max_tokens=400,
    timeout=600,
)


def build_audience() -> Agent:
    return Agent(
        role="Audience & Persona Strategist",
        goal="Build detailed buyer personas based on market analysis.",
        backstory="You are a marketing strategist who creates precise buyer personas. You translate market insights into real human profiles.",
        tools=[],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=1,
    )
