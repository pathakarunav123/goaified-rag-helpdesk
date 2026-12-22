# HR/IT Helpdesk RAG Agent

A retrieval-augmented helpdesk agent that answers employee HR/IT questions
**only from company policy documents**, cites its sources, and escalates to a
human team instead of guessing when retrieval confidence is low.

Built as a take-home assignment. Sample policy docs in `data/` are fictional
and meant to be replaced with real documents.

## Architecture

```
question
   │
   ▼
route()            keyword router → HR / IT / General      (app/agent.py)
   │
   ▼
TfidfIndex.search  chunked markdown docs, TF-IDF cosine    (app/retrieval.py)
   │
   ├── score < 0.20 ──► escalate to HR/IT team, no answer invented
   │
   ▼
compose_answer()   extractive answer + citations           (app/agent.py)
   │
   ▼
FastAPI  POST /ask · GET /search (debug) · GET /health     (app/main.py)
```

Design choices worth explaining:

- **Chunking by markdown heading** — one chunk per policy section keeps
  citations human-readable (`hr_policy.md > Casual and Sick Leave`).
- **TF-IDF with stdlib only** — no API key, no vector DB, runs anywhere;
  the index is behind one class (`TfidfIndex`) so embeddings + a vector
  store can replace it without touching the API.
- **Extractive answers** — the agent quotes retrieved policy text instead
  of generating free-form text, so it cannot hallucinate a policy.
  `compose_answer()` is the single seam for plugging in an LLM later,
  instructed to answer only from retrieved chunks.
- **Confidence threshold + escalation** — a wrong HR answer is worse than
  no answer, so low-confidence queries are escalated with the routed team.

## Setup & run

```bash
cd goaified-rag-helpdesk
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/docs or:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many casual leaves do I get?"}'

curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "My account is locked, how do I reset my password?"}'

# Out-of-scope question -> escalates instead of guessing:
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the stock price forecast?"}'
```

Tests (no server needed):

```bash
python3 -m unittest discover -s tests
```

## Example response

```json
{
  "question": "How many casual leaves do I get?",
  "category": "HR",
  "answer": "Based on hr_policy.md > Casual and Sick Leave: Employees get 12 casual leaves...",
  "confidence": 0.42,
  "citations": ["hr_policy.md > Casual and Sick Leave"],
  "escalate": false
}
```

## Hardest part

<!-- TODO (Somu): rewrite this in your own words after running it.
     Interviewers can tell. Suggested honest angle below. -->

The hardest part was deciding when the agent should **not** answer.
Retrieval always returns *something*, even for out-of-scope questions, so a
naive RAG demo happily answers a stock-price question with the leave policy.
Tuning the confidence threshold and adding explicit escalation (with HR/IT
routing) is what makes it behave like a helpdesk instead of a search box.
The trade-off: TF-IDF misses synonyms ("time off" vs "leave"), which is
exactly where embeddings would help next.

## What I would do next

1. Embeddings + vector store behind the same `TfidfIndex` interface.
2. LLM answer composition grounded in retrieved chunks, citations kept.
3. Feedback loop: thumbs-down answers become new docs / threshold tuning data.
4. Auth + per-department document permissions before any real deployment.

## Relocation

<!-- TODO (Somu): one or two lines in your own words, e.g. open to
     relocate / remote preference / earliest start date. -->
