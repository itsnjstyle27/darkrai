"""Signals for deciding whether a retrieved passage actually answers a question.

Retrieval always returns *something*, and on a small corpus every passage is
on-topic, so a passage score alone accepts questions the documents cannot
answer ("What is the dress code?" retrieves the working-hours section). The
evaluator combines three signals, calibrated on 14 answerable and 15
unanswerable questions about the bundled documents (all 29 classified
correctly; see docs/EVALUATION.md):

* passage similarity    >= 0.35 (bi-encoder, whole chunk)
* best sentence         >= 0.50 (bi-encoder, single sentence of the top passages)
* question-term coverage >= 0.60 (content words of the question found in the
  passage body or section heading; document-title words do not count, since
  every chunk carries the title)
"""

from __future__ import annotations

import re
from typing import List, Set, Tuple

PASSAGE_THRESHOLD = 0.35
SENTENCE_THRESHOLD = 0.5
COVERAGE_THRESHOLD = 0.6

# Question and instruction words that carry no content ("how often", "search the handbook for").
_STOPWORD_TEXT = """
what which when where does have with from that this there their about many much long show find tell give into each
your will they them were been being would could should shall must might need want like just also only very more most
some such than then over under after before while during because whether allowed the how can for who are get say
says did was has had you our its why any all not but per may often search look explain describe according
document documents please
"""
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def passage_parts(text: str) -> Tuple[str, str, str]:
    """Split a stored chunk into (document title, "title > section" line, body)."""
    head, _, body = text.partition("\n")
    if not body:
        return "", "", head
    return head.split(" > ")[0], head, body


def split_sentences(text: str) -> List[str]:
    return [sentence for sentence in re.split(r"(?<=[.!?])\s+", text) if len(sentence) > 8]


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def content_terms(text: str) -> Set[str]:
    return {_stem(word) for word in re.findall(r"[a-z0-9]+", text.lower()) if len(word) >= 3 and word not in _STOPWORDS}


def _same_term(a: str, b: str) -> bool:
    """Crude morphological match: "reimbursement"~"reimburses", "charge"~"charging"."""
    if a == b:
        return True
    shared = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        shared += 1
    return shared >= max(4, min(len(a), len(b)) - 2)


def _coverage(wanted: Set[str], available: Set[str]) -> float:
    if not wanted:
        return 1.0
    covered = {term for term in wanted if any(_same_term(term, other) for other in available)}
    return len(covered) / len(wanted)


def question_coverage(question: str, passage_text: str) -> float:
    """Fraction of the question's content words that the passage covers."""
    title, head, body = passage_parts(passage_text)
    section = head.split(" > ", 1)[1] if " > " in head else ""
    return _coverage(content_terms(question) - content_terms(title), content_terms(body) | content_terms(section))


def text_coverage(question: str, text: str) -> float:
    """Fraction of the question's content words found anywhere in a text, such as a web result's title and snippet."""
    return _coverage(content_terms(question), content_terms(text))
