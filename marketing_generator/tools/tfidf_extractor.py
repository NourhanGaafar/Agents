import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def extract_keywords(text: str, top_n: int = 15) -> list[str]:
    if not text or not text.strip():
        return []
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform([text])
        feature_names = vectorizer.get_feature_names_out()
        scores = tfidf_matrix.toarray()[0]
        top_indices = np.argsort(scores)[::-1][:top_n]
        return [feature_names[i] for i in top_indices if scores[i] > 0]
    except Exception:
        return []


def extract_keywords_from_multiple(texts: list[str], top_n: int = 15) -> list[str]:
    valid = [t for t in texts if t and t.strip()]
    if not valid:
        return []
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(valid)
        feature_names = vectorizer.get_feature_names_out()
        scores = tfidf_matrix.toarray().mean(axis=0)
        top_indices = np.argsort(scores)[::-1][:top_n]
        return [feature_names[i] for i in top_indices if scores[i] > 0]
    except Exception:
        return []
