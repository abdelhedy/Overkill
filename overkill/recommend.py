"""Constrained recommendation: lowest footprint subject to quality, latency and host constraints."""
from __future__ import annotations
from dataclasses import dataclass, field
import pandas as pd

OBJECTIVES = {"carbon": "carbon_g", "water": "water_ml", "energy": "energy_wh"}
# Output-length elasticity of energy estimated with a mixed-effects model on the dataset (see analysis report).
LENGTH_ELASTICITY = 0.86


@dataclass
class Request:
    task: str = "general"                 # key of catalog.TASKS or "general"
    length: str = "Medium"                # Short / Medium / Long / Extra Long
    objective: str = "carbon"             # carbon / water / energy
    baseline_model: str = "GPT-5 (high)"
    quality_floor: float = 0.95           # share of the baseline's task score to keep
    min_quality: float | None = None      # optional absolute floor (0-1), overrides the relative one
    max_latency_s: float | None = None
    allowed_hosts: list[str] = field(default_factory=list)
    exclude_caveats: bool = False         # drop models whose footprint is likely understated
    no_burden_shift: bool = True          # never trade carbon for more water (or energy), and vice versa


def _cell(cat: pd.DataFrame, req: Request) -> pd.DataFrame:
    c = cat[cat["length"] == req.length].copy()
    c = c.dropna(subset=[f"q_{req.task}"])
    return c


def recommend(cat: pd.DataFrame, req: Request, top: int = 5) -> dict:
    c = _cell(cat, req)
    qcol, ocol = f"q_{req.task}", OBJECTIVES[req.objective]
    base = c[c["Model"] == req.baseline_model]
    if base.empty:
        raise ValueError(f"Baseline {req.baseline_model!r} has no data for task={req.task}, length={req.length}")
    base = base.iloc[0]
    floor = req.min_quality if req.min_quality is not None else req.quality_floor * base[qcol]
    ok = c[c[qcol] >= floor - 1e-9]
    if req.max_latency_s:
        ok = ok[ok["latency_s"] <= req.max_latency_s]
    if req.allowed_hosts:
        ok = ok[ok["Host"].isin(req.allowed_hosts)]
    if req.no_burden_shift:
        ok = ok[(ok["carbon_g"] <= base["carbon_g"]) & (ok["water_ml"] <= base["water_ml"]) & (ok["energy_wh"] <= base["energy_wh"])]
    if req.exclude_caveats:
        ok = ok[~(ok["caveat_streamed_thinking"] | ok["caveat_size_label"])]
    ranked = ok.sort_values([ocol, qcol], ascending=[True, False])
    pick = ranked.iloc[0] if len(ranked) else base
    return {"baseline": base, "pick": pick, "alternatives": ranked.head(top), "floor": floor,
            "candidates": c, "feasible": len(ranked)}


def savings(base: pd.Series, pick: pd.Series, task: str) -> dict:
    q = f"q_{task}"
    out = {f"{k}_saved_pct": 100 * (1 - pick[v] / base[v]) for k, v in OBJECTIVES.items()}
    out["quality_retained_pct"] = 100 * pick[q] / base[q]
    out["latency_change_pct"] = 100 * (pick["latency_s"] / base["latency_s"] - 1)
    return out


def concise_factor(token_cut: float) -> float:
    """Footprint multiplier when the answer is `token_cut` (0-1) shorter."""
    return (1 - token_cut) ** LENGTH_ELASTICITY


def pareto(c: pd.DataFrame, task: str, objective: str = "carbon") -> pd.DataFrame:
    q, o = f"q_{task}", OBJECTIVES[objective]
    s = c.dropna(subset=[q]).sort_values([o, q], ascending=[True, False])
    best, keep = -1.0, []
    for i, r in s.iterrows():
        if r[q] > best:
            keep.append(i); best = r[q]
    return s.loc[keep]


# ---------------------------------------------------------------- project-aware (multi-capability) matching
def unused_capability_share(row: pd.Series, needed: list[str], caps: list[str]) -> float:
    """Share of a model's measured strengths (sum of its task scores) that lie in capabilities the user does not need."""
    scores = {c: row.get(f"q_{c}") for c in caps}
    scores = {c: v for c, v in scores.items() if pd.notna(v)}
    tot = sum(scores.values())
    return 100 * sum(v for c, v in scores.items() if c not in needed) / tot if tot else float("nan")


def recommend_profile(cat: pd.DataFrame, needed: list[str], weights: dict, baseline_model: str = "GPT-5 (high)",
                      quality_floor: float = 0.95, length: str = "Medium", objective: str = "carbon",
                      max_latency_s: float | None = None, allowed_hosts: list[str] | None = None,
                      no_burden_shift: bool = True, top: int = 5) -> dict:
    """Lowest-footprint model whose score on EVERY needed capability is >= floor x the baseline's score."""
    from .catalog import TASKS
    caps = list(TASKS)
    c = cat[cat["length"] == length].copy()
    ocol = OBJECTIVES[objective]
    base = c[c["Model"] == baseline_model]
    if base.empty:
        raise ValueError(f"No data for baseline {baseline_model!r}")
    base = base.iloc[0]
    needed = [n for n in needed if pd.notna(base.get(f"q_{n}"))] or needed
    ok = c.dropna(subset=[f"q_{n}" for n in needed])
    for n in needed:
        ok = ok[ok[f"q_{n}"] >= quality_floor * base[f"q_{n}"] - 1e-9]
    if max_latency_s:
        ok = ok[ok["latency_s"] <= max_latency_s]
    if allowed_hosts:
        ok = ok[ok["Host"].isin(allowed_hosts)]
    if no_burden_shift:
        ok = ok[(ok["carbon_g"] <= base["carbon_g"]) & (ok["water_ml"] <= base["water_ml"]) & (ok["energy_wh"] <= base["energy_wh"])]
    w = {n: weights.get(n, 0) for n in needed}
    tw = sum(w.values()) or 1
    ok = ok.assign(quality_kept=sum(w[n] / tw * ok[f"q_{n}"] / base[f"q_{n}"] for n in needed) * 100)
    ranked = ok.sort_values([ocol, "quality_kept"], ascending=[True, False])
    pick = ranked.iloc[0] if len(ranked) else base
    qk = float(sum(w[n] / tw * pick[f"q_{n}"] / base[f"q_{n}"] for n in needed) * 100)
    return {"baseline": base, "pick": pick, "alternatives": ranked.head(top), "needed": needed, "feasible": len(ranked),
            "quality_kept": qk,
            # how many times more footprint the baseline uses than the project actually needs
            "overprovision_x": {k: float(base[v] / pick[v]) for k, v in OBJECTIVES.items()},
            "unneeded_strengths": sorted([(t, float(base[f"q_{t}"])) for t in caps if t not in needed and pd.notna(base.get(f"q_{t}"))],
                                         key=lambda x: -x[1])[:3],
            "saved": {k: 100 * (1 - pick[v] / base[v]) for k, v in OBJECTIVES.items()}}


def recommend_general(cat: pd.DataFrame, baseline_model: str = "GPT-5 (high)", quality_floor: float = 0.95,
                      length: str = "Medium") -> pd.Series:
    """Capability-blind comparator: cheapest model keeping >= floor of the baseline's *overall* score."""
    c = cat[cat["length"] == length].dropna(subset=["q_general"])
    base = c[c["Model"] == baseline_model].iloc[0]
    ok = c[(c["q_general"] >= quality_floor * base["q_general"]) & (c["carbon_g"] <= base["carbon_g"]) & (c["water_ml"] <= base["water_ml"])]
    return ok.sort_values("carbon_g").iloc[0] if len(ok) else base
