"""Reproduce every number in the presentation: python run_evaluation.py path/to/master_environmental_dataset.csv
Pipeline: master CSV -> clean_dataset.clean() -> data/llm_env_clean_all_rows.csv -> catalog -> results."""
import sys, os, pandas as pd
from clean_dataset import clean as clean_master
from overkill.catalog import load_clean, build_catalog
from overkill import evaluate as ev
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
os.makedirs("results", exist_ok=True)
clean_master(sys.argv[1] if len(sys.argv) > 1 else "data/master_environmental_dataset.csv").to_csv("data/llm_env_clean_all_rows.csv", index=False)
clean = load_clean("data/llm_env_clean_all_rows.csv")
cat = build_catalog(clean); cat.to_csv("data/catalog.csv", index=False)
out = {}
for b in ["GPT-5 (high)", "Claude 4.5 Sonnet", "Gemini 2.5 Pro (AI Studio)"]:
    out[f"per_task_{b}"] = ev.per_task(cat, baseline=b)
pt = pd.concat(out.values()); pt.to_csv("results/per_task.csv", index=False)
cmp_ = ev.comparators(cat); cmp_.to_csv("results/comparators.csv", index=False)
wl = ev.workloads(cat); wl.to_csv("results/workloads.csv", index=False)
ts = ev.time_split(clean); ts.to_csv("results/time_split.csv", index=False)
cols = ["baseline", "task", "pick", "carbon_saved_pct", "carbon_saved_pct_worst", "water_saved_pct", "quality_retained_pct", "latency_change_pct", "feasible"]
print(pt[cols].round(1).to_string(index=False))
print(cmp_.groupby("strategy")[["carbon_saved_pct", "quality_retained_pct", "meets_floor"]].mean().round(1))
print(wl.round(2).to_string(index=False))
print(ts.round(1).to_string(index=False))
