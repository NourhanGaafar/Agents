import time
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from crewai.tools import tool

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

SKIP_TAGS = {"nav", "footer", "header", "aside", "script", "style", "noscript"}


def _scrape_url(url: str, timeout: int = 8) -> str:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        for tag in soup(list(SKIP_TAGS)):
            tag.decompose()
        paragraphs = soup.find_all(["p", "h1", "h2", "h3", "li"])
        text = " ".join(el.get_text(separator=" ", strip=True) for el in paragraphs)
        return text[:800].strip()
    except Exception as exc:
        return f"[Could not scrape {url}: {exc}]"


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web for a query and return scraped content from the top results."""
    results = []

    try:
        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=4))
    except Exception as exc:
        return f"[DuckDuckGo search failed: {exc}]"

    if not hits:
        return f"[No results found for: {query}]"

    for hit in hits:
        url     = hit.get("href") or hit.get("url", "")
        title   = hit.get("title", "")
        snippet = hit.get("body", "")

        results.append(f"### {title}\nURL: {url}\nSnippet: {snippet}")

        if url:
            page_text = _scrape_url(url)
            if page_text and not page_text.startswith("[Could not"):
                results.append(f"Content: {page_text}")

        time.sleep(1)

    return "\n\n".join(results) if results else "[No content retrieved]"
