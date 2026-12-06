"""Evaluate the project profiler (precision/recall per capability) and the savings of project-aware selection.
Usage: python evaluation/evaluate_profiler.py <projects_dir> <prefix: dev|heldout> [catalog.csv]

"oracle" savings use the true labels; "e2e" savings recommend from the PREDICTED profile and then check quality on
the TRUE needs, i.e. what a user actually gets including profiler mistakes."""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecoroute.profiler import profile_folder, required, CAPS
from ecoroute.recommend import recommend_profile, recommend_general

root = Path(sys.argv[1])
prefix = sys.argv[2] if len(sys.argv) > 2 else "dev"
cat = pd.read_csv(sys.argv[3] if len(sys.argv) > 3 else Path(__file__).resolve().parents[1] / "data" / "catalog.csv")
labels = json.load(open(root / "labels.json"))
rows, caprows, preds = [], [], {}
for name, truth in labels.items():
    needs, ev, _ = profile_folder(str(root / name))
    pred = required(needs)
    preds[name] = (pred, needs)
    rows.append(dict(project=name, truth=",".join(sorted(truth)), predicted=",".join(sorted(pred)), exact=set(pred) == set(truth),
                     weights=", ".join(f"{k}:{v:.2f}" for k, v in sorted(needs.items(), key=lambda x: -x[1]) if v > 0.01)))
    for c in CAPS:
        caprows.append(dict(project=name, cap=c, t=c in truth, p=c in pred))
R, C = pd.DataFrame(rows), pd.DataFrame(caprows)
per = []
for c, g in C.groupby("cap"):
    tp, fp, fn = (g.t & g.p).sum(), (~g.t & g.p).sum(), (g.t & ~g.p).sum()
    per.append(dict(capability=c, support=int(g.t.sum()), precision=tp / (tp + fp) if tp + fp else float("nan"),
                    recall=tp / (tp + fn) if tp + fn else float("nan")))
P = pd.DataFrame(per)
tp, fp, fn = (C.t & C.p).sum(), (~C.t & C.p).sum(), (C.t & ~C.p).sum()
micro = dict(precision=tp / (tp + fp), recall=tp / (tp + fn), exact_match=R.exact.mean())
pd.set_option("display.width", 250, "display.max_colwidth", 90)
print(R.to_string(index=False)); print(P.round(2).to_string(index=False)); print({k: round(v, 3) for k, v in micro.items()})

S = []
for name, truth in labels.items():
    for b in ["GPT-5 (high)", "Claude 4.5 Sonnet", "Gemini 2.5 Pro (AI Studio)"]:
        r = recommend_profile(cat, truth, {t: 1 for t in truth}, baseline_model=b)
        g = recommend_general(cat, baseline_model=b)
        base = r["baseline"]
        have = all(pd.notna(g.get(f"q_{t}")) for t in r["needed"])
        qg = sum(g[f"q_{t}"] / base[f"q_{t}"] for t in r["needed"]) / len(r["needed"]) * 100 if have else float("nan")
        e = recommend_profile(cat, preds[name][0], preds[name][1], baseline_model=b)
        ep, eb = e["pick"], e["baseline"]
        e_ok = all(pd.notna(ep.get(f"q_{t}")) and ep[f"q_{t}"] >= .95 * eb[f"q_{t}"] - 1e-9 for t in truth)
        e_q = min(ep[f"q_{t}"] / eb[f"q_{t}"] for t in truth if pd.notna(eb.get(f"q_{t}"))) * 100
        S.append(dict(e2e_pick=ep["Model"], e2e_carbon_saved=e["saved"]["carbon"], e2e_water_saved=e["saved"]["water"],
                      e2e_worst_true_skill_kept=e_q, e2e_meets_floor=e_ok, project=name, baseline=b, pick=r["pick"]["Model"], carbon_saved=r["saved"]["carbon"], water_saved=r["saved"]["water"],
                      quality_kept=r["quality_kept"], overprovision_x=r["overprovision_x"]["carbon"],
                      blind_pick=g["Model"], blind_carbon_saved=100 * (1 - g["carbon_g"] / base["carbon_g"]), blind_quality_kept=qg,
                      blind_meets_floor=bool(have and all(g[f"q_{t}"] >= .95 * base[f"q_{t}"] for t in r["needed"]))))
S = pd.DataFrame(S)
print(S.groupby("baseline")[["carbon_saved", "water_saved", "quality_kept", "overprovision_x", "blind_carbon_saved", "blind_quality_kept", "blind_meets_floor", "e2e_carbon_saved", "e2e_water_saved", "e2e_meets_floor"]].mean().round(2))
out = Path(__file__).resolve().parents[1] / "results"; out.mkdir(exist_ok=True)
R.to_csv(out / f"{prefix}_profiler_predictions.csv", index=False); P.to_csv(out / f"{prefix}_profiler_precision_recall.csv", index=False)
pd.DataFrame([micro]).to_csv(out / f"{prefix}_profiler_micro.csv", index=False); S.to_csv(out / f"{prefix}_project_savings.csv", index=False)
