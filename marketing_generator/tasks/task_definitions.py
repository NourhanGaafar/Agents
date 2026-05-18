from crewai import Task
from agents.researcher import build_researcher
from agents.analyst import build_analyst, prepare_context
from agents.audience import build_audience
from agents.content import build_content
from agents.strategist import build_strategist


def research_task(
    company_input: str,
    scraped_context: str = "",
    memory_context: str = "",
) -> Task:
    researcher = build_researcher()

    memory_block = (
        f"{memory_context}\n\n"
        if memory_context
        else ""
    )

    context_block = (
        f"\n\nWEB RESEARCH (pre-scraped and summarized):\n{scraped_context}\n"
        if scraped_context
        else ""
    )

    description = f"""
{memory_block}Research this product/company: {company_input}
{context_block}
Based on the web research above, extract and organize:
1. Top 3 competitors (names only)
2. 2-3 current market trends
3. Market size or growth signals (numbers if available)
4. 1-2 recent news items (headline + date if possible)

The web search results have been pre-summarized for clarity.
Be brief. Use bullet points.
"""

    expected_output = """
Competitors:
- [name 1]
- [name 2]
- [name 3]

Market Trends:
- [trend 1]
- [trend 2]

Market Size:
- [signal or statistic]

Recent News:
- [headline 1]
- [headline 2]
"""

    return Task(
        description=description.strip(),
        expected_output=expected_output.strip(),
        agent=researcher,
    )


def analyst_task(research_context: str) -> Task:
    analyst = build_analyst()

    # Pre-classify research sentences before phi3 reasons over them.
    # Saves output/classified_research.txt as a side-effect.
    enriched_context = prepare_context(research_context)[:600]

    description = f"""
The research below has been pre-classified into categories for your analysis.
Use the labelled sections to guide your SWOT — competitor features map to Threats,
market trends map to Opportunities, customer pain points map to Weaknesses.

{enriched_context}

Using ONLY this research, produce a structured analysis with these exact sections and labels:

SWOT ANALYSIS:
- Strengths: (what advantages does this product have)
- Weaknesses: (what internal limitations exist)
- Opportunities: (what market gaps can be exploited)
- Threats: (what competitors or trends pose risks)

MARKET GAPS:
- Gap 1: (unmet need in the market)
- Gap 2: (another unmet need)
- Gap 3: (another unmet need)

COMPETITOR WEAKNESSES:
- (list each competitor weakness on a bullet)

STRATEGIC OPPORTUNITIES:
- (list each strategic opportunity on a bullet)

Use exactly these headers. Be concise. No extra commentary.
"""

    expected_output = """
SWOT ANALYSIS:
- Strengths: ...
- Weaknesses: ...
- Opportunities: ...
- Threats: ...

MARKET GAPS:
- Gap 1: ...
- Gap 2: ...
- Gap 3: ...

COMPETITOR WEAKNESSES:
- ...

STRATEGIC OPPORTUNITIES:
- ...
""".strip()

    return Task(
        description=description.strip(),
        expected_output=expected_output,
        agent=analyst,
    )


def audience_task(analyst_context: str) -> Task:
    audience = build_audience()

    description = f"""
You are given the following market analysis:

{analyst_context[:600]}

Using ONLY this analysis, create exactly 2 buyer personas for this product.
Output them using these exact labels and format:

PERSONA 1:
- Name: (a realistic first name)
- Age: (a number)
- Profession: (job title or student type)
- Goals: (what they want to achieve)
- Pain Points: (what frustrates them)
- Preferred Channels: (Instagram, YouTube, email, etc.)
- Buying Triggers: (what makes them purchase)

PERSONA 2:
- Name: (a realistic first name)
- Age: (a number)
- Profession: (job title or student type)
- Goals: (what they want to achieve)
- Pain Points: (what frustrates them)
- Preferred Channels: (Instagram, YouTube, email, etc.)
- Buying Triggers: (what makes them purchase)

Use exactly these headers. No extra commentary.
"""

    expected_output = """
PERSONA 1:
- Name: ...
- Age: ...
- Profession: ...
- Goals: ...
- Pain Points: ...
- Preferred Channels: ...
- Buying Triggers: ...

PERSONA 2:
- Name: ...
- Age: ...
- Profession: ...
- Goals: ...
- Pain Points: ...
- Preferred Channels: ...
- Buying Triggers: ...
""".strip()

    return Task(
        description=description.strip(),
        expected_output=expected_output,
        agent=audience,
    )


def content_task(audience_context: str) -> Task:
    content = build_content()

    description = f"""
You are given these buyer personas:

{audience_context[:600]}

Write marketing content tailored to these personas. Use these exact section headers and format:

SLOGANS:
- Slogan 1: (short, punchy, memorable)
- Slogan 2: (different angle from Slogan 1)
- Slogan 3: (different angle from Slogan 2)

AD COPY:
- Social Media Ad: (2-3 sentences max, hook + benefit + CTA)
- Email Ad: (2-3 sentences max, personal tone + benefit + CTA)

SOCIAL MEDIA HOOKS:
- Hook 1: (one sentence that stops the scroll)
- Hook 2: (different angle, one sentence)

EMAIL SUBJECT LINES:
- Subject 1: (curiosity or benefit-driven, under 10 words)
- Subject 2: (different angle, under 10 words)

CAMPAIGN THEME:
- (one sentence describing the overarching campaign concept)

Use exactly these headers. Be creative but concise. No extra commentary.
"""

    expected_output = """
SLOGANS:
- Slogan 1: ...
- Slogan 2: ...
- Slogan 3: ...

AD COPY:
- Social Media Ad: ...
- Email Ad: ...

SOCIAL MEDIA HOOKS:
- Hook 1: ...
- Hook 2: ...

EMAIL SUBJECT LINES:
- Subject 1: ...
- Subject 2: ...

CAMPAIGN THEME:
- ...
""".strip()

    return Task(
        description=description.strip(),
        expected_output=expected_output,
        agent=content,
    )


def strategist_task(content_context: str, rag_context: str = "") -> Task:
    strategist = build_strategist()

    rag_block = (
        f"{rag_context}\n\n"
        "Use the provided marketing frameworks and examples above to ground your "
        "strategy in proven approaches.\n\n"
        if rag_context
        else ""
    )

    description = f"""
{rag_block}Marketing inputs:

{content_context}

Write a marketing strategy using ONLY these headers, one bullet per line:

EXECUTIVE SUMMARY:
AUDIENCE PROFILES:
COMPETITIVE POSITION:
CHANNEL PLAN:
CONTENT STRATEGY:
KPIS:
90-DAY ACTION PLAN:

Be specific. No extra commentary.
"""

    expected_output = """
EXECUTIVE SUMMARY:
- ...

AUDIENCE PROFILES:
- Persona 1: ...
- Persona 2: ...

COMPETITIVE POSITION:
- ...

CHANNEL PLAN:
- Primary Channel: ...
- Secondary Channel: ...
- Tertiary Channel: ...

CONTENT STRATEGY:
- ...

KPIS:
- KPI 1: ...
- KPI 2: ...
- KPI 3: ...

90-DAY ACTION PLAN:
- Days 1-30: ...
- Days 31-60: ...
- Days 61-90: ...
""".strip()

    return Task(
        description=description.strip(),
        expected_output=expected_output,
        agent=strategist,
    )
