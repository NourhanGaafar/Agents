from crewai import Agent, LLM

llm = LLM(
    model="ollama/phi3:latest",
    base_url="http://localhost:11434",
    timeout=1800,
    num_ctx=1024,
    max_tokens=400,
)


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
