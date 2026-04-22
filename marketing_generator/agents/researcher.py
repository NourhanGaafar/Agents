from crewai import Agent, LLM
from tools.search_tool import web_search

llm = LLM(
    model="ollama/phi3:latest",
    base_url="http://localhost:11434",
    timeout=1800,
    num_ctx=2048,
    max_tokens=500,
)


def build_researcher() -> Agent:
    return Agent(
        role="Market Research Specialist",
        goal="Find competitors, market trends, market size, and recent news for a given product.",
        backstory="You are a concise market analyst. You search the web and extract key facts.",
        tools=[web_search],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=2,
    )
