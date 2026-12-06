"""Documents attached to the prompt -> capability needs.

Unlike a project folder, an attachment is sent to the model, so it changes what the model must be able to do:
- an image (or a scanned PDF with no text layer) means the model must *see*: visual is required;
- a long document means it must hold it in context: long documents is required (by estimated tokens);
- the text inside (PDF, Word, slides, Markdown, code) is read with the same cues as the project scanner
  (equations -> maths, molecules -> science, imports -> coding...).
Text extraction uses pypdf / python-docx / python-pptx when installed; otherwise only the file type is used.
"""
from __future__ import annotations
import io, re
from collections import Counter, defaultdict
from pathlib import Path
from .profiler import CAPS, CODE_EXT, DATA_EXT, IMG_EXT, CUES
from .classify import RULES

LONG_TOKENS = 20_000      # beyond this the model needs a long context window (AA-LCR covers 10k-100k tokens)
CHARS_PER_TOKEN = 4


def _text(name: str, data: bytes) -> tuple[str, int | None]:
    """Return (extracted text, page count or None)."""
    ext = Path(name).suffix.lower()
    try:
        if ext == ".pdf":
            from pypdf import PdfReader
            r = PdfReader(io.BytesIO(data))
            return "\n".join((p.extract_text() or "") for p in r.pages[:300]), len(r.pages)
        if ext == ".docx":
            import docx
            return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs), None
        if ext == ".pptx":
            from pptx import Presentation
            return "\n".join(sh.text_frame.text for s in Presentation(io.BytesIO(data)).slides
                             for sh in s.shapes if sh.has_text_frame), None
    except Exception:
        return "", None
    if ext in CODE_EXT | {".md", ".txt", ".rst", ".tex", ".json", ".csv", ".tsv", ".yaml", ".yml"}:
        return data[:2_000_000].decode("utf-8", errors="ignore"), None
    return "", None


def attachment_profile(files: list[tuple[str, bytes]]) -> tuple[dict, dict]:
    """files = [(file name, bytes)]. Returns (cap -> weight summing to 1, cap -> evidence list)."""
    raw, ev = Counter(), defaultdict(list)
    for name, data in files:
        ext = Path(name).suffix.lower()
        if ext in IMG_EXT:
            raw["visual"] += 3
            ev["visual"].append(f"{name}: image attached, the model has to read it")
            continue
        if ext in CODE_EXT:
            raw["coding"] += 2
            ev["coding"].append(f"{name}: code file attached")
        if ext in DATA_EXT:
            raw["math"] += 1
            ev["math"].append(f"{name}: data table attached")
        text, pages = _text(name, data)
        tokens = len(text) // CHARS_PER_TOKEN
        if ext == ".pdf" and pages and tokens < 50 * pages:
            raw["visual"] += 3
            ev["visual"].append(f"{name}: {pages} pages with almost no text layer (scanned), the model has to read images")
        if tokens > LONG_TOKENS:
            raw["long_context"] += 2 + min(tokens, 200_000) / 40_000
            ev["long_context"].append(f"{name}: about {tokens:,} tokens, more than a short context holds")
        if not text:
            continue
        for cap, pats in CUES.items():
            hits = sum(min(len(re.findall(p, text, flags=re.I)), 20) for p in pats)
            if hits:
                raw[cap] += min(hits, 40) / 10
                ev[cap].append(f"{name}: {hits} {cap.replace('_', ' ')} cues in the text")
        words = max(len(text[:200_000].split()), 1)
        for cap, pat in RULES:
            hits = len(re.findall(pat, text[:200_000], flags=re.I))
            if cap != "coding" and hits >= 3 and hits / words * 1000 >= 2:  # >= 2 per 1,000 words; 'function'/'class' are common prose
                raw[cap] += min(hits, 30) / 15
                ev[cap].append(f"{name}: {hits} {cap.replace('_', ' ')} keywords")
    tot = sum(raw.values())
    return ({k: raw[k] / tot for k in CAPS} if tot else {}), dict(ev)


def merge(*profiles: dict) -> dict:
    """Average the non-empty profiles (prompt text and attachments count equally)."""
    ps = [p for p in profiles if p and sum(p.values())]
    if not ps:
        return {}
    return {k: sum(p.get(k, 0) for p in ps) / len(ps) for k in CAPS}
