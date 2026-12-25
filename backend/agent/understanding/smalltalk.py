"""Greetings, thanks, and questions about the assistant itself, answered without running a tool."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from backend.agent.understanding.casual import tidy
from backend.agent.understanding.table_question import Table

_GREETING = re.compile(
    r"(?:hi|hii+|hello|hey|yo|namaste|good (?:morning|afternoon|evening)|greetings)(?: there| darkrai)?|how are you(?: doing)?"
)
_THANKS = re.compile(
    r"(?:ok(?:ay)? )?(?:thanks|thank you|thx|ty)(?: (?:so much|a lot|darkrai|very much))?|(?:ok|okay|cool|great|nice|perfect|got it)"
)
_ABILITY = re.compile(
    r"(?:who|what) are you|(?:what|how much) can you do|what do you do|help(?: me)?|how do(?:es)? (?:you|this) work|"
    r"what can (?:i|we) ask(?: you)?|how do i use (?:you|this)|what is darkrai"
)
_FILES = re.compile(
    r"(?:what|which) (?:data|files?|datasets?|documents?|tables?)(?: files?)? (?:do (?:you|we|i) have|are (?:there|uploaded|available)|"
    r"can (?:you|i) (?:see|use|ask about)|have (?:i|we) uploaded)|(?:show|list)(?: me)?(?: all)?(?: my| the)? (?:files|datasets?|documents|data)|my files"
)


def reply(text: str, datasets: Dict[str, Dict], documents: List[str]) -> Optional[str]:
    """An answer when the whole message is small talk, else None."""
    value = re.sub(r"[^a-z\s]", "", (tidy(text) or text).lower()).strip() or text.lower().strip(" !.?")
    raw = re.sub(r"[^a-z\s]", "", text.lower()).strip()
    for candidate in (raw, value):
        if _GREETING.fullmatch(candidate):
            return "Hello. Ask me anything about your files, or give me a sum to work out."
        if _THANKS.fullmatch(candidate):
            return "You're welcome. Ask another whenever you like."
        if _FILES.fullmatch(candidate):
            return _describe_files(datasets, documents)
        if _ABILITY.fullmatch(candidate):
            return (
                "I answer questions about your files and work out sums. Upload a spreadsheet (CSV) and ask things like "
                "'total by region' or 'who has the highest score'; upload a document and ask what it says. "
                "I check every answer before I give it, and I tell you when I can't find one. "
                + _describe_files(datasets, documents)
            )
    return None


def _describe_files(datasets: Dict[str, Dict], documents: List[str]) -> str:
    if not datasets and not documents:
        return "You have not uploaded any files yet."
    parts = [f"{name} ({Table(name, meta).summary()})" for name, meta in datasets.items()]
    text = f"Your data: {'; '.join(parts)}." if parts else ""
    if documents:
        text = f"{text} Your documents: {', '.join(documents)}.".strip()
    return text
