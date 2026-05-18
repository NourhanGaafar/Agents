"""
RAG (Retrieval-Augmented Generation) store using ChromaDB + sentence-transformers.

On first run: reads knowledge_base/*.txt, chunks them, embeds with all-MiniLM-L6-v2,
              persists to output/chroma_db/
On re-runs:   loads existing collection — no re-embedding.

Public API:
    initialize_rag()                     -> None
    retrieve_relevant(query, top_k=3)    -> str
    get_strategy_context(company, audience) -> str
"""

from __future__ import annotations

import re
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
_PROJECT_ROOT  = Path(__file__).parent.parent
_KB_DIR        = _PROJECT_ROOT / "knowledge_base"
_CHROMA_DIR    = _PROJECT_ROOT / "output" / "chroma_db"
_COLLECTION    = "marketing_knowledge"
_CHUNK_WORDS   = 200

# Module-level singletons — initialised once, reused for every call
_client     = None
_collection = None
_model      = None


# ── Internal helpers ──────────────────────────────────────────────────────────

def _get_model():
    """Lazy-load the sentence-transformer model (downloads ~80 MB on first use)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        print("[RAG] Loading embedding model (all-MiniLM-L6-v2)...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        print("[RAG] Embedding model ready.")
    return _model


def _chunk_text(text: str, chunk_size: int = _CHUNK_WORDS) -> list[str]:
    """Split text into overlapping ~chunk_size-word chunks by paragraph, then words."""
    # Prefer paragraph-level splits first
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []

    for para in paragraphs:
        words = para.split()
        if len(words) <= chunk_size:
            chunks.append(para)
        else:
            # Slide over long paragraphs with 20-word overlap
            for i in range(0, len(words), chunk_size - 20):
                chunk = " ".join(words[i : i + chunk_size])
                if chunk.strip():
                    chunks.append(chunk.strip())

    return [c for c in chunks if len(c.split()) >= 15]  # drop tiny fragments


def _load_knowledge_base() -> tuple[list[str], list[str], list[dict]]:
    """Read all .txt files from knowledge_base/ and return (ids, documents, metadatas)."""
    ids, docs, metas = [], [], []
    chunk_idx = 0

    if not _KB_DIR.exists():
        print(f"[RAG] Warning: knowledge_base/ directory not found at {_KB_DIR}")
        return ids, docs, metas

    for txt_file in sorted(_KB_DIR.glob("*.txt")):
        source = txt_file.name
        text   = txt_file.read_text(encoding="utf-8")
        chunks = _chunk_text(text)
        for chunk in chunks:
            ids.append(f"chunk_{chunk_idx}")
            docs.append(chunk)
            metas.append({"source": source})
            chunk_idx += 1
        print(f"[RAG]   {source}: {len(chunks)} chunks")

    return ids, docs, metas


# ── Public API ────────────────────────────────────────────────────────────────

def initialize_rag() -> None:
    """
    Build or load the ChromaDB vector store.
    Safe to call multiple times — subsequent calls are no-ops.
    """
    global _client, _collection

    if _collection is not None:
        return  # already initialised

    try:
        import chromadb

        _CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client     = chromadb.PersistentClient(path=str(_CHROMA_DIR))
        _collection = _client.get_or_create_collection(name=_COLLECTION)

        if _collection.count() > 0:
            print(f"[RAG] Loaded existing ChromaDB collection "
                  f"({_collection.count()} chunks) from {_CHROMA_DIR}")
            return

        # First run — embed and persist
        print(f"[RAG] Building knowledge base from {_KB_DIR} ...")
        ids, docs, metas = _load_knowledge_base()

        if not docs:
            print("[RAG] No documents found — RAG will return empty context.")
            return

        model      = _get_model()
        embeddings = model.encode(docs, show_progress_bar=False).tolist()

        _collection.add(
            ids        = ids,
            documents  = docs,
            embeddings = embeddings,
            metadatas  = metas,
        )
        print(f"[RAG] Knowledge base built and persisted: {len(docs)} chunks total.")

    except Exception as exc:
        print(f"[RAG] Initialization failed (pipeline continues without RAG): {exc}")
        _collection = None


def retrieve_relevant(query: str, top_k: int = 3) -> str:
    """
    Find the top_k most semantically similar chunks from the knowledge base.

    Returns a formatted string:
        RELEVANT MARKETING KNOWLEDGE:
        [Source: marketing_frameworks.txt]
        <chunk text>
        ...
    Returns empty string on any failure.
    """
    if _collection is None or _collection.count() == 0:
        return ""

    try:
        model           = _get_model()
        query_embedding = model.encode([query]).tolist()

        results = _collection.query(
            query_embeddings = query_embedding,
            n_results        = min(top_k, _collection.count()),
            include          = ["documents", "metadatas"],
        )

        chunks    = results["documents"][0]   # list[str]
        metadatas = results["metadatas"][0]   # list[dict]

        if not chunks:
            return ""

        lines = ["RELEVANT MARKETING KNOWLEDGE:"]
        for chunk, meta in zip(chunks, metadatas):
            source = meta.get("source", "unknown")
            lines.append(f"\n[Source: {source}]")
            lines.append(chunk.strip())

        return "\n".join(lines)

    except Exception as exc:
        print(f"[RAG] Retrieval failed: {exc}")
        return ""


def get_strategy_context(company: str, audience: str = "") -> str:
    """
    Build a smart query from company + audience info and retrieve relevant chunks.

    Returns formatted context string ready to be prepended to the strategy task.
    """
    if _collection is None:
        initialize_rag()

    query = (
        f"marketing strategy frameworks and campaign examples for {company}. "
        f"audience: {audience}. "
        "AIDA SOSTAC STP 4Ps student Gen Z peer recommendation viral growth"
    )

    context = retrieve_relevant(query, top_k=3)
    return context
