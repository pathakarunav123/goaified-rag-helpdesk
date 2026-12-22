# Loom demo script (~3 minutes)

Record after you have run it once yourself. Speak in your own words —
this is a flow, not a teleprompter.

## 0:00 – Intro (20s)
"Hi, I'm Arunav. This is my HR/IT helpdesk RAG agent. It answers employee
questions only from policy documents, cites sources, and escalates instead
of guessing."

## 0:20 – Architecture (40s)
Show README diagram / file tree.
- `data/` — policy docs, chunked by heading
- `app/retrieval.py` — TF-IDF index, stdlib only, swappable for embeddings
- `app/agent.py` — routing, confidence threshold, escalation
- `app/main.py` — FastAPI: `/ask`, `/search`, `/health`

## 1:00 – Live demo (80s)
Server running, use http://127.0.0.1:8000/docs or curl:
1. "How many casual leaves do I get?" → HR answer + citation + confidence
2. "My account is locked, how do I reset my password?" → routed IT
3. "What is the stock price forecast?" → escalates, does not hallucinate
   ← spend a second here, this is the differentiator

## 2:20 – Hardest part (30s)
"The hardest part was knowing when NOT to answer. Retrieval always returns
something, so I added a confidence threshold and escalation. TF-IDF misses
synonyms like 'time off' vs 'leave' — embeddings are the next step."

## 2:50 – Close (10s)
"Next steps: embeddings, LLM composition grounded in chunks, feedback loop.
Thanks for watching."

## Before recording checklist
- [ ] `python3 -m unittest discover -s tests` passes
- [ ] Server starts clean, /docs loads
- [ ] README hardest-part + relocation sections rewritten in your words
- [ ] No API keys / personal tabs visible on screen
