"""Helpdesk agent: route -> retrieve -> answer with citations, or escalate.

The answer is extractive by design: it quotes the retrieved policy text
instead of generating free-form text, so the agent cannot hallucinate a
policy that does not exist. `compose_answer` is the single seam where an
LLM call can be plugged in later (pass retrieved chunks as context and
keep the citations).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .retrieval import TfidfIndex

# Below this cosine score we do not trust retrieval enough to answer.
CONFIDENCE_THRESHOLD = 0.20

_IT_HINTS = {
    "password", "login", "vpn", "laptop", "wifi", "wi-fi", "email",
    "outlook", "software", "install", "access", "account", "locked",
    "printer", "network", "mfa", "otp", "hardware", "monitor",
}
_HR_HINTS = {
    "leave", "leaves", "holiday", "salary", "payroll", "payslip", "bonus",
    "appraisal", "notice", "resign", "joining", "offer", "probation",
    "attendance", "wfh", "remote", "benefits", "insurance",
}


def route(question: str) -> str:
    words = set(question.lower().replace("-", " ").split())
    it = len(words & _IT_HINTS)
    hr = len(words & _HR_HINTS)
    if it > hr:
        return "IT"
    if hr > it:
        return "HR"
    return "General"


@dataclass
class Answer:
    question: str
    category: str
    answer: str
    confidence: float
    citations: list[str] = field(default_factory=list)
    escalate: bool = False


def compose_answer(question: str, hits: list) -> str:
    """Extractive answer from the top retrieved chunk(s).

    TODO (Somu): optionally replace with an LLM call that is instructed
    to answer ONLY from the chunks below and to cite them.
    """
    top_chunk = hits[0][0]
    lines = [ln.strip("- ").strip() for ln in top_chunk.text.splitlines() if ln.strip()]
    body = " ".join(lines)
    return f"Based on {top_chunk.citation}: {body}"


class HelpdeskAgent:
    def __init__(self, index: TfidfIndex) -> None:
        self.index = index

    def ask(self, question: str, top_k: int = 3) -> Answer:
        category = route(question)
        hits = self.index.search(question, top_k=top_k)
        if not hits or hits[0][1] < CONFIDENCE_THRESHOLD:
            return Answer(
                question=question,
                category=category,
                answer=(
                    "I could not find this in the HR/IT policy docs, so I "
                    f"am escalating it to the {category} team instead of guessing."
                ),
                confidence=hits[0][1] if hits else 0.0,
                escalate=True,
            )
        return Answer(
            question=question,
            category=category,
            answer=compose_answer(question, hits),
            confidence=hits[0][1],
            citations=[chunk.citation for chunk, _ in hits],
        )
