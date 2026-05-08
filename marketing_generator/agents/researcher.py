from crewai import Agent, LLM

llm = LLM(
    model="ollama/phi3:latest",
    base_url="http://localhost:11434",
    max_tokens=400,
    timeout=120,
)


def build_researcher() -> Agent:
    return Agent(
        role="Market Research Specialist",
        goal="Find competitors, market trends, market size, and recent news for a given product.",
        backstory="You are a concise market analyst. You read pre-gathered web research and extract key facts.",
        tools=[],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=2,
    )
