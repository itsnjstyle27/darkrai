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

A fourth was added for near misses: what the question is about must be in the
passage. "Maternity leave days" shares two words of three with the annual leave
section, which says nothing about maternity leave.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

PASSAGE_THRESHOLD = 0.35
SENTENCE_THRESHOLD = 0.5
COVERAGE_THRESHOLD = 0.6
CLOSEST_THRESHOLD = 0.6  # the passage checker's score above which a rejected passage is still worth showing

# Question and instruction words that carry no content ("how often", "search the handbook for").
_STOPWORD_TEXT = """
what which when where does have with from that this there their about many much long show find tell give into each
your will they them were been being would could should shall must might need want like just also only very more most
some such than then over under after before while during because whether allowed the how can for who are get say
says did was has had you our its why any all and not but per may too often search look explain describe according
document documents please
am an as at be by do go he if in is it me my no of ok on or so to up us vs we
"""
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())
# What is asked about a thing, as opposed to the thing itself: "cost" and "limit" in "student ticket cost" and "guest
# limit". Documents seldom repeat these words ("Tickets are 500 rupees"), so a passage may answer without them.
_ATTRIBUTE_TEXT = """
cost costs price prices fee fees charge charges amount amounts total rate limit limits maximum minimum max min
time times timing timings hour hours duration length deadline date dates day days week weeks month months year years
rule rules policy allowance allowed permitted included provided required needed last
size weight speed number count kind type capacity level range height width distance life lifespan period term percent
percentage kg km cm mb gb tb
take start end open close opening closing work works happen happens
"""
_ATTRIBUTES = frozenset(_ATTRIBUTE_TEXT.split())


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
    found = re.findall(r"[a-z0-9]+", text.lower())
    return {_stem(word) for word in found if len(word) >= 2 and word not in _STOPWORDS}  # "ac room", "tv channels"


def words(text: str) -> List[str]:
    found = re.findall(r"[a-z][a-z-]+|\d+(?:st|nd|rd|th)?", text.lower())
    return list(dict.fromkeys(word for word in found if len(word) > 1))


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


def asked_words(question: str, title: str = "") -> List[str]:
    """The question's own content words as typed; those of the document title are in every passage and say nothing."""
    terms = content_terms(question) - content_terms(title) or content_terms(question)
    asked = [w for w in words(question) if any(_same_term(term, w) or w.startswith(term) for term in terms)]
    return asked or sorted(terms) or [question]


def missing_subjects(question: str, passage_text: str) -> List[str]:
    """The words saying what the question is about, "maternity" and "leave", that are nowhere in the passage."""
    title, head, body = passage_parts(passage_text)
    available = content_terms(body) | content_terms(head.split(" > ", 1)[1] if " > " in head else "")
    measured = re.findall(r"\bhow ([a-z]+)", question.lower())  # "how late", "how heavy": what is asked
    subjects = [w for w in asked_words(question, title) if w not in _ATTRIBUTES and w not in measured]
    return [w for w in subjects if not any(_same_term(t, o) for t in content_terms(w) or {w} for o in available)]


def text_coverage(question: str, text: str) -> float:
    """Fraction of the question's content words found anywhere in a text, such as a web result's title and snippet."""
    return _coverage(content_terms(question), content_terms(text))


def word_rule(question: str, matches: List[Dict[str, Any]]) -> Dict[str, bool]:
    """The signals above, as named checks."""
    best = max((float(item.get("score", 0.0)) for item in matches), default=0.0)
    top = str(matches[0].get("text", "")) if matches else ""
    checks = {
        "relevant_passage": best >= PASSAGE_THRESHOLD,
        "covers_question_terms": bool(matches) and question_coverage(question, top) >= COVERAGE_THRESHOLD,
        "covers_subject": bool(matches) and not missing_subjects(question, top),
    }
    sentence_scores = [float(item["sentence_score"]) for item in matches[:2] if "sentence_score" in item]
    if sentence_scores:
        checks["supporting_sentence"] = max(sentence_scores) >= SENTENCE_THRESHOLD
    return checks


def relevance_checks(question: str, matches: List[Dict[str, Any]]) -> Dict[str, bool]:
    """The named checks a set of retrieved passages must pass to count as an answer.

    Short questions rarely share enough words with their answer to pass the word
    rule, so the trained passage checker (``ml/answerability``) can accept one too.
    """
    if any(item.get("answers") for item in matches):
        return {"answers_question": True}
    return word_rule(question, matches)


def answers_question(question: str, matches: List[Dict[str, Any]]) -> bool:
    return bool(matches) and all(relevance_checks(question, matches).values())


def closest_passage(matches: List[Dict[str, Any]]) -> Optional[Dict[str, str]]:
    """A passage worth pointing to when none clearly answers the question, or None."""
    best = max(matches, key=lambda item: float(item.get("answer_score", 0.0)), default=None)
    if best is None or float(best.get("answer_score", 0.0)) < CLOSEST_THRESHOLD:
        return None
    return {"document": str(best.get("document", "")), "text": str(best.get("sentence", ""))}


def best_passage(matches: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The passage to answer from: the one the checker accepts, else the one with the closest sentence."""
    accepted = [item for item in matches if item.get("answers")]
    if accepted:
        return max(accepted, key=lambda item: float(item["answer_score"]))
    supported = [item for item in matches[:2] if item.get("sentence")]
    return max(supported, key=lambda item: float(item.get("sentence_score", 0.0))) if supported else matches[0]
