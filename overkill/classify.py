"""Tiny, transparent prompt-to-task classifier (keyword rules, runs offline, no API key)."""
import re

RULES = [
    ("visual", r"\b(image|photo|picture|screenshot|diagram|chart|figure|scan|ocr|detect objects|segment)\b"),
    ("coding", r"\b(code|function|bug|debug|python|javascript|sql|regex|compile|stack ?trace|refactor|api|class|script|unit test)\b"),
    ("math", r"\b(prove|equation|integral|derivative|solve for|probability|theorem|matrix|algebra|calculus|\d+\s*[\+\-\*/\^]\s*\d+)\b"),
    ("long_context", r"\b(summari[sz]e (this|the) (report|document|paper|contract|pdf)|these documents|long document|attached (file|report)|transcript)\b"),
    ("agentic_tool_use", r"\b(book|schedule|search the web|call the api|use the tool|agent|automate|workflow|send an email|browse)\b"),
    ("science_reasoning", r"\b(physics|chemistry|biology|molecule|quantum|hypothesis|experiment|research question|explain why)\b"),
    ("instruction_following", r"\b(write|rewrite|draft|email|letter|essay|translate|format|bullet points|tone|paraphrase|in \d+ words)\b"),
    ("knowledge_qa", r"\b(what is|who (is|was)|when did|where is|define|history of|capital of|how many)\b"),
]


def classify(prompt: str) -> tuple[str, list[str]]:
    """Return (task, matched_rules). Falls back to 'general' when nothing matches."""
    text = prompt.lower()
    hits = [(t, len(re.findall(rx, text))) for t, rx in RULES]
    hits = [(t, n) for t, n in hits if n]
    if not hits:
        return "general", []
    hits.sort(key=lambda x: -x[1])
    return hits[0][0], [t for t, _ in hits]


def length_hint(prompt: str) -> str:
    """Guess the expected answer length bucket from the request wording."""
    t = prompt.lower()
    if re.search(r"\b(one word|yes or no|short|brief|one sentence|tl;?dr)\b", t):
        return "Short"
    if re.search(r"\b(detailed|in depth|comprehensive|full report|step by step|long)\b", t):
        return "Long"
    return "Medium"
