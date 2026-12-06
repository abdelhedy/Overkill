"""Evaluate the local SLM exactly as the app calls it (overkill.slm.judge through Ollama).

1. Complexity: public questions with KNOWN difficulty
   - MATH (Hendrycks) levels 1-5          -> Spearman correlation between level and predicted complexity
   - ARC-Easy vs ARC-Challenge, GSM8K (grade school) vs AIME (competition) -> AUC "hard scored above easy"
2. Skills: the 579 real open-source projects (labels = their authors' topic tags), using
   evaluation/real_projects_summaries.jsonl. Precision/recall per skill, next to the frozen rules.
3. Footprint of the SLM itself: CodeCarbon energy per call, compared with the saving of one switch.

Usage (needs Ollama running with the model pulled, and `pip install -r requirements-train.txt codecarbon`):
    python evaluation/evaluate_slm.py --limit 40      # quick run: 40 items per difficulty group, 150 projects
    python evaluation/evaluate_slm.py                 # full run
Writes results/slm_complexity.csv, results/slm_skills.csv, results/slm_summary.json.
"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from overkill import slm
from overkill.catalog import TASK_LABELS

SCORED = ["coding", "visual", "math", "science_reasoning"]
LABEL_TO_CAP = {v: k for k, v in TASK_LABELS.items()}


def difficulty_items(limit: int, seed: int = 0) -> list[dict]:
    from datasets import load_dataset
    rng, items = random.Random(seed), []

    def take(rows, field, group, level, k):
        rows = [r for r in rows if r.get(field)]
        rng.shuffle(rows)
        items.extend({"group": group, "level": level, "text": str(r[field])[:1500]} for r in rows[:k])

    try:
        math = load_dataset("EleutherAI/hendrycks_math", "algebra", split="test").to_list() + \
               load_dataset("EleutherAI/hendrycks_math", "number_theory", split="test").to_list()
        for lv in range(1, 6):
            take([r for r in math if r["level"] == f"Level {lv}"], "problem", "MATH", lv, limit)
    except Exception as e:
        print("skip MATH:", e)
    for cfg, lv in [("ARC-Easy", 1), ("ARC-Challenge", 2)]:
        try:
            take(load_dataset("allenai/ai2_arc", cfg, split="test").to_list(), "question", "ARC", lv, limit)
        except Exception as e:
            print("skip", cfg, e)
    try:
        take(load_dataset("openai/gsm8k", "main", split="test").to_list(), "question", "GSM8K vs AIME", 1, limit)
        take(load_dataset("AI-MO/aimo-validation-aime", split="train").to_list(), "problem", "GSM8K vs AIME", 2, limit)
    except Exception as e:
        print("skip GSM8K/AIME:", e)
    return items


def auc(lo: list[float], hi: list[float]) -> float:
    """P(hard item scored above easy item), ties count half."""
    w = sum((h > l) + 0.5 * (h == l) for h in hi for l in lo)
    return w / (len(lo) * len(hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100, help="items per difficulty group")
    ap.add_argument("--projects", type=int, default=0, help="real projects to judge (0 = all 579)")
    ap.add_argument("--model", default=slm.DEFAULT_MODEL)
    a = ap.parse_args()
    if not slm.available(a.model):
        sys.exit(f"Ollama not reachable at {slm.OLLAMA_URL} or model {a.model} not pulled.")
    try:
        from codecarbon import OfflineEmissionsTracker
        tracker = OfflineEmissionsTracker(country_iso_code="TUN", log_level="error", save_to_file=False)
    except Exception:
        tracker = None
    if tracker:
        tracker.start()
    t0, calls = time.time(), 0

    # 1. complexity
    rows = []
    for it in difficulty_items(a.limit):
        out = slm.judge(it["text"], model=a.model); calls += 1
        if out:
            rows.append({**it, "complexity": out["complexity"], "skills": ",".join(out["skills"])})
    C = pd.DataFrame(rows, columns=["group", "level", "text", "complexity", "skills"])
    C.drop(columns="text").to_csv(ROOT / "results" / "slm_complexity.csv", index=False)
    summary = {"model": a.model}
    m = C[C.group == "MATH"]
    if len(m):
        summary["math_spearman"] = round(m["level"].corr(m["complexity"], method="spearman"), 3)
        summary["math_mean_complexity_by_level"] = m.groupby("level")["complexity"].mean().round(2).to_dict()
    for g in ["ARC", "GSM8K vs AIME"]:
        x = C[C.group == g]
        if len(x):
            summary[f"auc_{g}"] = round(auc(list(x[x.level == 1].complexity), list(x[x.level == 2].complexity)), 3)
            summary[f"mean_complexity_{g}"] = x.groupby("level")["complexity"].mean().round(2).to_dict()

    # 2. skills on real projects
    P = [json.loads(l) for l in open(ROOT / "evaluation" / "real_projects_summaries.jsonl")]
    if a.projects:
        P = random.Random(0).sample(P, a.projects)
    srows = []
    for p in P:
        out = slm.judge("", project=p["summary"], model=a.model); calls += 1
        truth = {LABEL_TO_CAP[x.strip()] for x in p["true_needs"].split(",")}
        rules = {LABEL_TO_CAP[x.strip()] for x in str(p["rules_predicted"]).split(",") if x.strip() in LABEL_TO_CAP}
        slm_set = set(out["skills"]) if out else set()              # any level >= 1
        core = {k for k, v in out["levels"].items() if v >= 2} if out else set()  # important or core
        srows.append({"project": p["project"], "true": ",".join(sorted(truth)), "slm": ",".join(sorted(slm_set)),
                      "rules": ",".join(sorted(rules)), "complexity": out["complexity"] if out else None,
                      "slm_levels": json.dumps(out["levels"]) if out else "",
                      **{f"c_{c}": c in core for c in SCORED},
                      **{f"t_{c}": c in truth for c in SCORED}, **{f"s_{c}": c in slm_set for c in SCORED},
                      **{f"r_{c}": c in rules for c in SCORED}})
    S = pd.DataFrame(srows)
    S.to_csv(ROOT / "results" / "slm_skills.csv", index=False)
    per = {}
    names = {"s": "slm_any_level", "c": "slm_level2plus", "r": "rules"}
    for who in ["s", "c", "r"]:
        for c in SCORED:
            t, p = S[f"t_{c}"], S[f"{who}_{c}"]
            tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
            per[f"{names[who]}_{c}"] = {"precision": round(tp / (tp + fp), 3) if tp + fp else None,
                                                             "recall": round(tp / (tp + fn), 3) if tp + fn else None}
    summary["skills"] = per
    summary["projects"] = len(S)

    # 3. footprint of the SLM
    secs = time.time() - t0
    summary["calls"], summary["seconds_per_call"] = calls, round(secs / calls, 2)
    if tracker:
        tracker.stop()
        kwh = tracker.final_emissions_data.energy_consumed
        summary["wh_per_call"] = round(kwh * 1000 / calls, 4)
        summary["note"] = "compare with the energy saved by one switch, e.g. GPT-5 (high) -> o3: 23.3 - 4.0 = 19.3 Wh per answer"
    json.dump(summary, open(ROOT / "results" / "slm_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
