"""FastAPI entrypoint.

Run:  uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .agent import HelpdeskAgent
from .retrieval import build_index

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

app = FastAPI(title="HR/IT Helpdesk RAG Agent")
agent = HelpdeskAgent(build_index(DATA_DIR))


class AskRequest(BaseModel):
    question: str = Field(min_length=3, examples=["How many casual leaves do I get?"])
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks_indexed": len(agent.index.chunks)}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    result = agent.ask(req.question, top_k=req.top_k)
    return {
        "question": result.question,
        "category": result.category,
        "answer": result.answer,
        "confidence": result.confidence,
        "citations": result.citations,
        "escalate": result.escalate,
    }


@app.get("/search")
def search(q: str, top_k: int = 3) -> dict:
    """Debug endpoint: raw retrieval hits without answer composition."""
    hits = agent.index.search(q, top_k=top_k)
    return {
        "query": q,
        "hits": [
            {"citation": chunk.citation, "score": score, "text": chunk.text}
            for chunk, score in hits
        ],
    }
