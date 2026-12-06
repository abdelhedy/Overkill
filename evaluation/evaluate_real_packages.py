"""Independent test on real PyPI projects labelled by their authors' trove classifiers (see evaluation/PROTOCOL_real.md).
Usage: python evaluation/evaluate_real_packages.py <dir with labels.json>"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecoroute.profiler import profile_folder, required
from ecoroute.recommend import recommend_profile

SCORED = ["coding", "visual", "math", "science_reasoning"]
root = Path(sys.argv[1]); labels = json.load(open(root / "labels.json"))
cat = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "catalog.csv")
rows = []
for name, truth in labels.items():
    needs, _, s = profile_folder(str(root / name))
    pred = required(needs)
    e = recommend_profile(cat, pred, needs, "GPT-5 (high)")
    p, b = e["pick"], e["baseline"]
    ok = all(p[f"q_{t}"] >= .95 * b[f"q_{t}"] - 1e-9 for t in truth)
    rows.append(dict(project=name, truth=",".join(truth), predicted=",".join(pred), pick=p["Model"],
                     carbon_saved=e["saved"]["carbon"], water_saved=e["saved"]["water"], meets_floor=ok,
                     worst_true_kept=min(p[f"q_{t}"] / b[f"q_{t}"] for t in truth) * 100,
                     **{f"t_{c}": c in truth for c in SCORED}, **{f"p_{c}": c in pred for c in SCORED}))
R = pd.DataFrame(rows)
per = []
for c in SCORED:
    t, p = R[f"t_{c}"], R[f"p_{c}"]
    tp, fp, fn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum()
    per.append(dict(capability=c, positives=int(t.sum()), predicted=int(p.sum()),
                    precision=tp / (tp + fp) if tp + fp else float("nan"), recall=tp / (tp + fn) if tp + fn else float("nan")))
P = pd.DataFrame(per)
pd.set_option("display.width", 200)
print(P.round(2).to_string(index=False))
print(f"n={len(R)}  floor met {R.meets_floor.mean():.0%}  carbon saved {R.carbon_saved.mean():.1f}%  water {R.water_saved.mean():.1f}%")
out = Path(__file__).resolve().parents[1] / "results"
R.to_csv(out / "real_pypi_predictions.csv", index=False); P.to_csv(out / "real_pypi_precision_recall.csv", index=False)
