"""Offline evaluation of EcoRoute against clearly defined baselines.

Success metric: % reduction in carbon (and water) per query versus the baseline, subject to keeping
>= 95% of the baseline's score on the benchmarks that match each task (quality retention).
"""
from __future__ import annotations
import pandas as pd
from .catalog import TASKS, build_catalog
from .recommend import Request, recommend, savings, concise_factor

ALL_TASKS = list(TASKS) + ["general"]
WORKLOADS = {  # share of queries per task; illustrative user profiles
    "Developer team": {"coding": .5, "agentic_tool_use": .2, "long_context": .15, "instruction_following": .15},
    "University students": {"math": .25, "science_reasoning": .25, "knowledge_qa": .3, "instruction_following": .2},
    "Business office": {"instruction_following": .35, "long_context": .25, "knowledge_qa": .25, "agentic_tool_use": .15},
}


def per_task(cat, baseline="GPT-5 (high)", floor=.95, length="Medium", objective="carbon"):
    rows = []
    for t in ALL_TASKS:
        try:
            r = recommend(cat, Request(task=t, baseline_model=baseline, quality_floor=floor, length=length, objective=objective))
        except ValueError:
            continue
        b, p = r["baseline"], r["pick"]
        s = savings(b, p, t)
        s.update(task=t, baseline=baseline, pick=p["Model"], pick_host=p["Host"], feasible=r["feasible"],
                 base_carbon_g=b["carbon_g"], pick_carbon_g=p["carbon_g"], base_water_ml=b["water_ml"], pick_water_ml=p["water_ml"],
                 # pessimistic bound: pick at its high scenario vs baseline at its low scenario
                 carbon_saved_pct_worst=100 * (1 - p["carbon_g_hi"] / b["carbon_g_lo"]),
                 water_saved_pct_worst=100 * (1 - p["water_ml_hi"] / b["water_ml_lo"]))
        rows.append(s)
    return pd.DataFrame(rows)


def comparators(cat, baseline="GPT-5 (high)", length="Medium"):
    """Task-aware routing vs simpler strategies, all measured against the same baseline."""
    c = cat[cat["length"] == length]
    base = c[c["Model"] == baseline].iloc[0]
    one = recommend(cat, Request(task="general", baseline_model=baseline, length=length))["pick"]
    cheapest = c.sort_values("carbon_g").iloc[0]
    rows = []
    for t in TASKS:
        q = f"q_{t}"
        aware = recommend(cat, Request(task=t, baseline_model=baseline, length=length))["pick"]
        for name, m in [("Task-aware EcoRoute", aware), ("One eco model for everything", one), ("Always the lowest-carbon model", cheapest)]:
            qv = m[q]
            rows.append(dict(task=t, strategy=name, model=m["Model"], carbon_saved_pct=100 * (1 - m["carbon_g"] / base["carbon_g"]),
                             quality_retained_pct=100 * qv / base[q] if pd.notna(qv) else float("nan"),
                             meets_floor=bool(pd.notna(qv) and qv >= .95 * base[q])))
    return pd.DataFrame(rows)


def workloads(cat, baseline="GPT-5 (high)", length="Medium", concise=0.3):
    pt = per_task(cat, baseline, length=length).set_index("task")
    rows = []
    for name, mix in WORKLOADS.items():
        b = sum(w * pt.loc[t, "base_carbon_g"] for t, w in mix.items())
        p = sum(w * pt.loc[t, "pick_carbon_g"] for t, w in mix.items())
        bw = sum(w * pt.loc[t, "base_water_ml"] for t, w in mix.items())
        pw = sum(w * pt.loc[t, "pick_water_ml"] for t, w in mix.items())
        k = concise_factor(concise)
        # g/query x 1e6 queries = tonnes; mL/query x 1e6 queries = m3
        rows.append(dict(workload=name, baseline_tCO2e_per_1M=b, eco_tCO2e_per_1M=p, eco_concise_tCO2e_per_1M=p * k,
                         baseline_m3_water_per_1M=bw, eco_m3_water_per_1M=pw, eco_concise_m3_water_per_1M=pw * k,
                         carbon_saved_pct=100 * (1 - p / b), carbon_saved_pct_with_concise=100 * (1 - p * k / b),
                         water_saved_pct=100 * (1 - pw / bw), min_quality_retained_pct=min(pt.loc[t, "quality_retained_pct"] for t in mix)))
    return pd.DataFrame(rows)


def time_split(clean, as_of="2026-03-31", baseline="GPT-5 (high)", length="Medium"):
    """Choose with data available at `as_of`, then score the choice on the latest measurements."""
    past, now = build_catalog(clean, as_of=as_of), build_catalog(clean)
    rows = []
    for t in ALL_TASKS:
        try:
            pick = recommend(past, Request(task=t, baseline_model=baseline, length=length))["pick"]["Model"]
        except ValueError:
            continue
        cn = now[now["length"] == length].set_index("Model")
        if pick not in cn.index or baseline not in cn.index:
            rows.append(dict(task=t, pick_as_of=pick, still_available=False)); continue
        b, p, q = cn.loc[baseline], cn.loc[pick], f"q_{t}"
        rows.append(dict(task=t, pick_as_of=pick, still_available=True,
                         carbon_saved_pct_later=100 * (1 - p["carbon_g"] / b["carbon_g"]),
                         quality_retained_pct_later=100 * p[q] / b[q], meets_floor_later=bool(p[q] >= .95 * b[q])))
    return pd.DataFrame(rows)
