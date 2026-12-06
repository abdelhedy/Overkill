"""Prompt -> capability probabilities. Uses the trained classifier if models/prompt_classifier.joblib exists
(see train_prompt_classifier.py), otherwise the transparent keyword rules in classify.py."""
from __future__ import annotations
from pathlib import Path
from .classify import classify
from .profiler import CAPS

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "prompt_classifier.joblib"
TRAINED_TO_CAP = {"coding": "coding", "math": "math", "science": "science_reasoning", "knowledge": "knowledge_qa",
                  "writing": "instruction_following", "long_document": "long_context", "agent": "agentic_tool_use",
                  "visual": "visual"}
_model = None


def _load():
    global _model
    if _model is None and MODEL_PATH.exists():
        import joblib
        from sentence_transformers import SentenceTransformer
        bundle = joblib.load(MODEL_PATH)
        _model = (SentenceTransformer(bundle["encoder"], device="cpu"), bundle["clf"])
    return _model


def prompt_profile(prompt: str) -> tuple[dict, str]:
    """Return (cap -> probability, method used)."""
    if not prompt.strip():
        return {}, "none"
    m = _load()
    if m:
        enc, clf = m
        proba = clf.predict_proba(enc.encode([prompt]))[0]
        out = {k: 0.0 for k in CAPS}
        for lab, p in zip(clf.classes_, proba):
            out[TRAINED_TO_CAP.get(lab, lab)] += float(p)
        return out, "trained classifier (MiniLM + logistic regression)"
    task, hits = classify(prompt)
    out = {k: 0.0 for k in CAPS}
    hits = [h for h in hits if h in out] or ([task] if task in out else ["knowledge_qa"])
    for h in hits:  # every capability the prompt mentions counts, not only the top one
        out[h] = 1.0 / len(hits)
    return out, "keyword rules (train the classifier to upgrade)"
