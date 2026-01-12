import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DOC_DIR = DATA_DIR / "knowledge_docs"
INDEX_PATH = Path(os.getenv("FAISS_INDEX_PATH", DATA_DIR / "vector_store.faiss"))
DOCSTORE_PATH = DATA_DIR / "docstore.json"

_embedder = None
_index = None
_docstore = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def load_documents() -> List[Tuple[str, str]]:
    docs: List[Tuple[str, str]] = []
    for path in DOC_DIR.glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        docs.append((path.name, text))
    return docs


def chunk_text(text: str, chunk_size: int = 350, overlap: int = 60) -> List[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = max(end - overlap, end) if overlap >= chunk_size else max(end - overlap, 0)
    return chunks


def build_index() -> None:
    docs = load_documents()
    embedder = get_embedder()

    texts = []
    metadata = []
    for source, text in docs:
        for chunk in chunk_text(text):
            if not chunk.strip():
                continue
            texts.append(chunk)
            metadata.append({"source": source})

    if not texts:
        raise RuntimeError("No knowledge documents found to index.")

    embeddings = embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    DOCSTORE_PATH.write_text(json.dumps({"texts": texts, "meta": metadata}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built FAISS index with {len(texts)} chunks at {INDEX_PATH}")


def _load_index():
    global _index, _docstore
    if _index is None or _docstore is None:
        if not INDEX_PATH.exists() or not DOCSTORE_PATH.exists():
            build_index()
        _index = faiss.read_index(str(INDEX_PATH))
        _docstore = json.loads(DOCSTORE_PATH.read_text(encoding="utf-8"))
    return _index, _docstore


def retrieve_context(query: str, k: int = 4) -> List[str]:
    index, docstore = _load_index()
    embedder = get_embedder()
    query_vec = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, ids = index.search(query_vec, min(k, index.ntotal))
    results = []
    for idx in ids[0]:
        if idx < len(docstore["texts"]):
            results.append(docstore["texts"][idx])
    return results


def main():
    parser = argparse.ArgumentParser(description="Manage RAG index.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the FAISS index from knowledge docs.")
    args = parser.parse_args()
    if args.rebuild:
        build_index()
    else:
        print("Use --rebuild to rebuild the index.")


if __name__ == "__main__":
    main()
