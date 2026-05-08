import json
import spacy

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def extract_entities(text: str) -> dict:
    entities = {
        "competitors": [],
        "locations": [],
        "money": [],
        "products": [],
        "dates": [],
    }
    if not text or not text.strip():
        return entities
    try:
        nlp = _get_nlp()
        doc = nlp(text[:100_000])
        label_map = {
            "ORG": "competitors",
            "GPE": "locations",
            "MONEY": "money",
            "PRODUCT": "products",
            "DATE": "dates",
        }
        seen = {k: set() for k in entities}
        for ent in doc.ents:
            key = label_map.get(ent.label_)
            if key and ent.text not in seen[key]:
                seen[key].add(ent.text)
                entities[key].append(ent.text)
    except Exception:
        pass
    return entities


def format_entities(entities: dict) -> str:
    def fmt(lst):
        return ", ".join(lst) if lst else "none"

    lines = [
        "ENTITIES FOUND:",
        f"- Competitors: {fmt(entities['competitors'])}",
        f"- Locations:   {fmt(entities['locations'])}",
        f"- Money:       {fmt(entities['money'])}",
        f"- Products:    {fmt(entities['products'])}",
        f"- Dates:       {fmt(entities['dates'])}",
    ]
    return "\n".join(lines)
