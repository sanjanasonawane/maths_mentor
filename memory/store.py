import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from dotenv import load_dotenv

from rag.pipeline import get_embedder

load_dotenv()

DB_PATH = Path(os.getenv("MEMORY_DB_PATH", Path(__file__).resolve().parent.parent / "data" / "memory.sqlite"))


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            input_text TEXT,
            parsed_json TEXT,
            retrieved_docs TEXT,
            final_answer TEXT,
            verifier_confidence REAL,
            needs_hitl INTEGER,
            user_feedback TEXT,
            embedding TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def log_interaction(
    input_text: str,
    parsed_json: Dict[str, Any],
    retrieved_docs: List[str],
    final_answer: str,
    verifier_confidence: float,
    needs_hitl: bool,
    user_feedback: str = "",
):
    init_db()
    embedder = get_embedder()
    embedding_vec = embedder.encode([input_text], convert_to_numpy=True, normalize_embeddings=True)[0]
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO interactions (input_text, parsed_json, retrieved_docs, final_answer, verifier_confidence, needs_hitl, user_feedback, embedding)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            input_text,
            json.dumps(parsed_json, ensure_ascii=False),
            json.dumps(retrieved_docs, ensure_ascii=False),
            final_answer,
            verifier_confidence,
            int(needs_hitl),
            user_feedback,
            json.dumps(embedding_vec.tolist()),
        ),
    )
    conn.commit()
    conn.close()


def _fetch_all() -> List[Tuple]:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, input_text, parsed_json, final_answer, verifier_confidence, needs_hitl, user_feedback, embedding FROM interactions"
    ).fetchall()
    conn.close()
    return rows


def search_similar(query: str, k: int = 3) -> List[Dict[str, Any]]:
    rows = _fetch_all()
    if not rows:
        return []
    embedder = get_embedder()
    q_vec = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    scored = []
    for row in rows:
        emb = np.array(json.loads(row[7]))
        score = float(np.dot(q_vec, emb))
        scored.append(
            {
                "id": row[0],
                "input_text": row[1],
                "parsed_json": json.loads(row[2]),
                "final_answer": row[3],
                "verifier_confidence": row[4],
                "needs_hitl": bool(row[5]),
                "user_feedback": row[6],
                "similarity": score,
            }
        )
    scored.sort(key=lambda x: x["similarity"], reverse=True)
    return scored[:k]
