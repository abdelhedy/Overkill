"""Run the frozen profiler + recommender on each real-project sample and write one tracking row per project.
Usage: python evaluation/track_real_projects.py <sampleA_dir> <sampleC_dir>   (each with labels.json + meta.json)"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from overkill.profiler import profile_folder, required
from overkill.recommend import recommend_profile
from overkill.catalog import TASK_LABELS

SCORED = ["coding", "visual", "math", "science_reasoning"]
cat = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "catalog.csv")
rows = []
for sample, d in zip(["A", "C"], sys.argv[1:3]):
    d = Path(d); meta = json.load(open(d / "meta.json"))
    for name, truth in json.load(open(d / "labels.json")).items():
        m = meta[name]
        needs, ev, s = profile_folder(str(d / name))
        pred = required(needs)
        e = recommend_profile(cat, pred, needs, "GPT-5 (high)")
        p, b = e["pick"], e["baseline"]
        kept = {t: p[f"q_{t}"] / b[f"q_{t}"] * 100 for t in truth}
        rows.append(dict(
            sample=sample, stage=m.get("stage", ""), project=name, github=m.get("github", ""), pypi=m["pypi"],
            author_topic_tags="; ".join(t.replace("Topic :: ", "") for t in m["tags"]),
            true_needs=", ".join(TASK_LABELS[t] for t in truth),
            predicted_needs=", ".join(TASK_LABELS[t] for t in pred),
            predicted_weights=", ".join(f"{TASK_LABELS[k]} {v:.0%}" for k, v in sorted(needs.items(), key=lambda x: -x[1]) if v >= .05),
            evidence=" | ".join(f"{TASK_LABELS[k]}: {ev[k][0]}" for k in pred if ev.get(k))[:300],
            recommended_model=p["Model"], baseline="GPT-5 (high)",
            carbon_saved_pct=round(e["saved"]["carbon"], 1), water_saved_pct=round(e["saved"]["water"], 1),
            worst_true_skill_kept_pct=round(min(kept.values()), 1),
            meets_quality_floor=all(v >= 95 - 1e-6 for v in kept.values()),
            needs_correct=set(t for t in pred if t in SCORED) == set(truth),
            **{f"true_{c}": c in truth for c in SCORED}, **{f"pred_{c}": c in pred for c in SCORED}))
R = pd.DataFrame(rows)
out = Path(__file__).resolve().parents[1] / "results"
R.to_csv(out / "real_projects_tracking.csv", index=False)
summ = []
for grp, g in [("A (93)", R[R["sample"] == "A"]), ("C fresh (%d)" % (R["sample"] == "C").sum(), R[R["sample"] == "C"]),
               ("C random part only", R[(R["sample"] == "C") & (R.stage == "random")]), ("All (%d)" % len(R), R)]:
    row = dict(set=grp, projects=len(g), carbon_saved_pct=g.carbon_saved_pct.mean(), water_saved_pct=g.water_saved_pct.mean(),
               floor_met_pct=100 * g.meets_quality_floor.mean(), all_needs_correct_pct=100 * g.needs_correct.mean())
    for c in SCORED:
        t, p = g[f"true_{c}"], g[f"pred_{c}"]
        tp, fp, fn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum()
        row[f"{c}_n"] = int(t.sum()); row[f"{c}_precision"] = tp / (tp + fp) if tp + fp else None; row[f"{c}_recall"] = tp / (tp + fn) if tp + fn else None
    summ.append(row)
S = pd.DataFrame(summ).round(2)
S.to_csv(out / "real_projects_summary.csv", index=False)
pd.set_option("display.width", 250); print(S.T.to_string())
