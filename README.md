AI Planet Math Mentor
=====================

Problem summary
---------------  
Build a multimodal math mentor that accepts text, images, or audio math problems; cleans and parses them into structured JSON; retrieves supporting knowledge via a small RAG pipeline; routes to a topic-specific solver; verifies and explains the answer; and keeps a memory of interactions with human-in-the-loop (HITL) checkpoints for low confidence stages.

Architecture
------------
```mermaid
flowchart LR
    Input[User Input\nText/Image/Audio] --> MM[Multimodal Layer\nOCR/ASR/Text]
    MM --> Parser[Parser Agent\nstructured JSON]
    Parser --> Router[Intent Router]
    Router --> RAG[RAG Retriever\nFAISS + embeddings]
    RAG --> Solver[Solver Agent\nLLM + Python]
    Solver --> Verifier[Verifier Agent\nchecks + confidence]
    Verifier --> Explainer[Explainer Agent\nstudent friendly]
    Explainer --> UI[Streamlit UI]
    Verifier -->|Low confidence| HITL[HITL UI]
    MM -->|Low conf/clarify| HITL
    Parser -->|needs_clarification| HITL
    HITL --> Memory[Memory Layer\nSQLite]
    Explainer --> Memory
    Memory --> Router
```

Project structure
-----------------
```
math_mentor/
├─ app.py                 # Streamlit UI + orchestration
├─ agents/                # LLM-driven agents
├─ multimodal/            # OCR/ASR/text input handling
├─ rag/                   # Chunking, embeddings, retrieval
├─ memory/                # Interaction memory (SQLite)
├─ data/knowledge_docs/   # Domain knowledge sources
├─ requirements.txt
└─ .env.example
```

Quick start
-----------
1) Create a virtual env and install deps:
```
pip install -r requirements.txt
```
2) Copy `.env.example` to `.env` and set `OPENAI_API_KEY` (or change the LLM provider in `agents/common.py`).
3) (Optional) Rebuild embeddings after editing knowledge docs:
```
python -m rag.pipeline --rebuild
```
4) Run the app:
```
streamlit run app.py
```

Notes
-----
- OCR uses `pytesseract`; ensure Tesseract is installed and on PATH (or swap the OCR call in `multimodal/handlers.py`).
- ASR uses `whisper` and requires ffmpeg; swap for cloud ASR if needed.
- The system keeps a lightweight SQLite memory at `data/memory.sqlite` and a FAISS index at `data/vector_store.faiss`.

Deployment (Streamlit Cloud / HuggingFace Spaces)
-------------------------------------------------
1. Push this folder to GitHub (public/private).
2. On Streamlit Cloud, create a new app, point to `math_mentor/app.py`, and add secrets for `OPENAI_API_KEY`.
3. Ensure ffmpeg and tesseract are available or switch to cloud OCR/ASR services in `multimodal/handlers.py`.
4. On HuggingFace Spaces, pick the Streamlit SDK, set `app_file="math_mentor/app.py"`, and add the same secrets in Space variables.