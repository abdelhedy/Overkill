"""Train the prompt -> capability classifier used by the app (optional upgrade over the keyword rules).

Runs on a laptop CPU in ~10 min or on free Google Colab. Needs internet access to Hugging Face once.
    pip install -r requirements-train.txt
    python train_prompt_classifier.py            # writes models/prompt_classifier.joblib + results/prompt_classifier_report.txt

Labels come from public datasets whose prompts are already tagged by task (no paid API, no hand labelling):
    coding        openai/openai_humaneval (prompt), google-research-datasets/mbpp (text)
    math          openai/gsm8k (question), qwedsacf/competition_math (problem)
    science       allenai/sciq (question), Idavidrein/gpqa is gated so we use sciq + ai2_arc (ARC-Challenge)
    knowledge     mandarjoshi/trivia_qa (rc.nocontext question)
    writing       google/IFEval (prompt), tatsu-lab/alpaca (writing-type instructions)
    long_document ccdv/arxiv-summarization ("Summarise this paper: " + abstract prefix)
    agent         Salesforce/xlam-function-calling-60k (query)
    visual        HuggingFaceM4/VQAv2 questions (question text only)
Each class is capped at N_PER_CLASS examples. Evaluation = stratified 80/20 split, macro-F1 + confusion matrix,
plus a cross-dataset check (train without one source, test on it) to show it generalises beyond dataset style.
"""
from __future__ import annotations
import random
from pathlib import Path

N_PER_CLASS = 800
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
ROOT = Path(__file__).resolve().parent
SOURCES = [  # (label, dataset, config, split, field, prefix)
    ("coding", "openai/openai_humaneval", None, "test", "prompt", ""),
    ("coding", "google-research-datasets/mbpp", "full", "train", "text", ""),
    ("math", "openai/gsm8k", "main", "train", "question", ""),
    ("math", "qwedsacf/competition_math", None, "train", "problem", ""),
    ("science", "allenai/sciq", None, "train", "question", ""),
    ("science", "allenai/ai2_arc", "ARC-Challenge", "train", "question", ""),
    ("knowledge", "mandarjoshi/trivia_qa", "rc.nocontext", "train", "question", ""),
    ("writing", "google/IFEval", None, "train", "prompt", ""),
    ("long_document", "ccdv/arxiv-summarization", "section", "train", "abstract", "Summarise this long paper and list its key findings: "),
    ("agent", "Salesforce/xlam-function-calling-60k", None, "train", "query", ""),
    ("visual", "HuggingFaceM4/VQAv2", None, "validation", "question", "Look at the attached image. "),
]


def load_examples(seed: int = 0) -> list[tuple[str, str, str]]:
    from datasets import load_dataset
    rng = random.Random(seed)
    rows = []
    per_source = {}
    for lab, *_ in SOURCES:
        per_source[lab] = per_source.get(lab, 0) + 1
    for lab, name, cfg, split, field, prefix in SOURCES:
        k = N_PER_CLASS // per_source[lab]
        try:
            ds = load_dataset(name, cfg, split=f"{split}[:{k * 3}]")
        except Exception as e:  # gated / renamed dataset: skip, report
            print(f"!! skipped {name}: {e.__class__.__name__}")
            continue
        texts = [prefix + str(t)[:1500] for t in ds[field] if t]
        rng.shuffle(texts)
        rows += [(t, lab, name) for t in texts[:k]]
        print(f"{lab:14s} {name:45s} {min(k, len(texts))}")
    return rows


def main():
    import joblib
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split

    rows = load_examples()
    X_txt, y, src = map(list, zip(*rows))
    enc = SentenceTransformer(ENCODER, device="cpu")
    X = enc.encode(X_txt, batch_size=64, show_progress_bar=True)
    y, src = np.array(y), np.array(src)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    clf = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced").fit(Xtr, ytr)
    pred = clf.predict(Xte)
    report = ["== Stratified 80/20 split ==", classification_report(yte, pred, digits=3),
              "Confusion matrix (rows=truth): " + ", ".join(clf.classes_), str(confusion_matrix(yte, pred, labels=clf.classes_))]

    # Cross-dataset generalisation: for labels with 2 sources, hold one source out entirely.
    report.append("\n== Leave-one-source-out (does it learn the task, not the dataset style?) ==")
    for lab in sorted(set(y)):
        names = sorted(set(src[y == lab]))
        if len(names) < 2:
            continue
        held = names[-1]
        m = src != held
        c2 = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced").fit(X[m], y[m])
        acc = float((c2.predict(X[~m]) == lab).mean())
        report.append(f"{lab:14s} held-out source {held:40s} recall {acc:.3f}")

    clf = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced").fit(X, y)  # final model on all data
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"encoder": ENCODER, "clf": clf}, ROOT / "models" / "prompt_classifier.joblib")
    report.insert(0, f"macro-F1 (80/20) = {f1_score(yte, pred, average='macro'):.3f}   n={len(y)}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "prompt_classifier_report.txt").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
