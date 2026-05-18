import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from crewai.tools import tool
from duckduckgo_search import DDGS

from tools.ner_extractor import extract_entities, format_entities
from tools.summarizer import summarize_text
from tools.tfidf_extractor import extract_keywords_from_multiple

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
    scraped_texts = []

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
                page_text = summarize_text(page_text)
                results.append(f"Content: {page_text}")
                scraped_texts.append(page_text)

        time.sleep(1)

    output_dir = Path(__file__).parent.parent / "output"
    output_dir.mkdir(exist_ok=True)

    # ── Parallel NLP: TF-IDF keywords + spaCy NER run simultaneously ──────────
    combined_text = " ".join(scraped_texts)
    keywords, entities = [], {}

    if scraped_texts:
        t_nlp = time.time()
        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                future_kw  = executor.submit(extract_keywords_from_multiple, scraped_texts)
                future_ent = executor.submit(extract_entities, combined_text)
                keywords   = future_kw.result()
                entities   = future_ent.result()
            print(f"[NLP] Preprocessing completed in {time.time() - t_nlp:.1f}s")
        except Exception as exc:
            print(f"[NLP] Parallel execution failed, falling back to sequential: {exc}")
            keywords = extract_keywords_from_multiple(scraped_texts)
            entities = extract_entities(combined_text)
    # ─────────────────────────────────────────────────────────────────────────

    (output_dir / "keywords.txt").write_text("\n".join(keywords), encoding="utf-8")

    if keywords:
        kw_section = "\n\nKEY TERMS EXTRACTED:\n" + "\n".join(f"- {kw}" for kw in keywords)
        results.append(kw_section)

    (output_dir / "entities.json").write_text(
        json.dumps(entities, indent=2), encoding="utf-8"
    )
    results.append("\n\n" + format_entities(entities))

    return "\n\n".join(results) if results else "[No content retrieved]"
