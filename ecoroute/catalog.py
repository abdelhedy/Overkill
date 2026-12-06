"""Step 2 of the pipeline: build the model catalog from the cleaned dataset (output of clean_dataset.py).

Single pipeline: master_environmental_dataset.csv -> clean_dataset.py -> data/llm_env_clean_all_rows.csv
-> this module (average duplicates, drop carried-forward rows, last 14 days of genuine measurements per model and
length, streamed-thinking correction, task scores) -> data/catalog.csv.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

ID_COLS = ["SnapshotDate", "Model", "API ID", "Company", "Size", "Hardware", "Host", "length", "ContextWindow"]

TASKS = {
    "coding": ["LiveCodeBench (Coding)", "SciCode (Coding)", "Terminal-Bench Hard (Agentic Coding & Terminal Use)"],
    "math": ["AIME 2025 (Competition Math)"],
    "science_reasoning": ["GPQA Diamond (Scientific Reasoning)", "Humanity's Last Exam (Reasoning & Knowledge)"],
    "knowledge_qa": ["MMLU-Pro (Reasoning & Knowledge)"],
    "instruction_following": ["IFBench (Instruction Following)"],
    "long_context": ["AA-LCR (Long Context Reasoning)"],
    "agentic_tool_use": ["𝜏²-Bench Telecom (Agentic Tool Use)"],
    "visual": ["MMMU-Pro (Visual Reasoning)"],
}
CORE_TASKS = ["coding", "math", "science_reasoning", "knowledge_qa", "instruction_following", "long_context", "agentic_tool_use"]
TASK_LABELS = {
    "coding": "Coding", "math": "Maths", "science_reasoning": "Science & hard reasoning",
    "knowledge_qa": "Knowledge Q&A", "instruction_following": "Writing & instruction following",
    "long_context": "Long documents", "agentic_tool_use": "Agents & tool use", "visual": "Images & visual reasoning", "general": "General (all tasks)",
}
LENGTH_TOKENS = {"Short": 300, "Medium": 1000, "Long": 1500, "Extra Long": 2000}
NAME_FIXES = {"Gemini 2.5 Pro (AI_Studio)": "Gemini 2.5 Pro (AI Studio)"}
# Known caveats found during the audit; surfaced in the app next to each model.
STREAMED_THINKING = r"^(?:Claude (?:3\.7|4)|Grok 3 mini Reasoning)"
SUSPECT_SIZE = {"Llama 4 Maverick", "Llama 4 Scout", "Claude 3 Haiku", "Claude 3.5 Haiku", "Gemini 2.5 Flash (Vertex)"}
METRICS = ["Energy (Wh)", "Carbon (gCO2e)", "Water (Site & Source, mL)"]


def _num(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.replace(",", "", regex=False).str.replace("−", "-", regex=False).str.strip()
    pct = s.str.endswith("%")
    v = pd.to_numeric(s.str.rstrip("%"), errors="coerce")
    v[pct] = v[pct] / 100
    return v


# clean CSV column -> internal name used below (inverse of the renaming in clean_dataset.py, only what we use)
FROM_CLEAN = {
    "model": "Model", "api_id": "API ID", "company": "Company", "size_class": "Size", "hardware": "Hardware", "host": "Host",
    "context_window_tokens": "ContextWindow", "output_tokens": "Query Length",
    "pue": "PUE", "cif_kgco2e_per_kwh": "CIF", "wue_site_l_per_kwh": "WUE (Site)", "wue_source_l_per_kwh": "WUE (Source)",
    "first_answer_token_s": "First AnswerToken (s)", "ttft_median_s": "MedianFirst Chunk (s)", "tps_median": "MedianTokens/s",
    "energy_wh": "Mean Combined Energy (Wh)", "energy_wh_low": "Mean Min Energy (Wh)", "energy_wh_high": "Mean Max Energy (Wh)",
    "carbon_g": "Mean Combined Carbon (gCO2e)", "carbon_g_low": "Mean Min Carbon (gCO2e)", "carbon_g_high": "Mean Max Carbon (gCO2e)",
    "water_ml": "Mean Combined Water (Site & Source, mL)", "water_ml_low": "Mean Min Water (Site & Source, mL)",
    "water_ml_high": "Mean Max Water (Site & Source, mL)",
    "mmlu_pro": "MMLU-Pro (Reasoning & Knowledge)", "gpqa_diamond": "GPQA Diamond (Scientific Reasoning)",
    "hle": "Humanity's Last Exam (Reasoning & Knowledge)", "aime_2025": "AIME 2025 (Competition Math)",
    "livecodebench": "LiveCodeBench (Coding)", "scicode": "SciCode (Coding)",
    "terminal_bench_hard": "Terminal-Bench Hard (Agentic Coding & Terminal Use)", "ifbench": "IFBench (Instruction Following)",
    "aa_lcr": "AA-LCR (Long Context Reasoning)", "tau2_bench_telecom": "𝜏²-Bench Telecom (Agentic Tool Use)",
    "mmmu_pro": "MMMU-Pro (Visual Reasoning)",
}
TOKENS_LENGTH = {v: k for k, v in LENGTH_TOKENS.items()}


def load_clean(path: str = "data/llm_env_clean_all_rows.csv") -> pd.DataFrame:
    """Read the cleaned dataset written by clean_dataset.py (formats, names and missing energy already fixed there)."""
    df = pd.read_csv(path, low_memory=False)
    df = df[["date"] + list(FROM_CLEAN)].rename(columns=FROM_CLEAN)
    df["length"] = df["Query Length"].map(TOKENS_LENGTH)
    df["SnapshotDate"] = df["date"]
    df["date"] = pd.to_datetime(df["date"])
    # duplicated (date, model, length) measurements (flag is_duplicate_key in the clean CSV): average them
    num = [c for c in df.select_dtypes("number").columns if c not in ID_COLS]
    first = df.groupby(["date", "Model", "length"])[[c for c in ID_COLS if c not in ("Model", "length")]].first()
    df = df.groupby(["date", "Model", "length"])[list(num)].mean().join(first).reset_index()
    # carried-forward rows (same as is_carried_forward, recomputed after averaging duplicates)
    df = df.sort_values(["Model", "length", "date"])
    key = ["Mean Combined Energy (Wh)", "MedianTokens/s", "MedianFirst Chunk (s)"]
    prev = df.groupby(["Model", "length"])[key].shift()
    df["stale"] = (df[key].values == prev.values).all(axis=1)
    return df


def _effort(m: str) -> str:
    for e in ["minimal", "low", "medium", "high"]:
        if f"({e})" in m:
            return e
    return "default"


def build_catalog(df: pd.DataFrame, as_of: str | None = None, window_days: int = 14) -> pd.DataFrame:
    """One row per (model, prompt length) using the last `window_days` of genuine measurements up to `as_of`.

    Only models still listed on the last snapshot date (<= as_of) are kept, so the catalog reflects
    what a user could actually choose at that time.
    """
    d = df if as_of is None else df[df["date"] <= pd.Timestamp(as_of)]
    last_day = d["date"].max()
    alive = set(d.loc[d["date"] == last_day, "Model"])
    g = d[(~d["stale"]) & d["Model"].isin(alive)]
    end = g.groupby(["Model", "length"])["date"].transform("max")
    g = g[g["date"] > end - pd.Timedelta(days=window_days)]
    agg = {}
    for m in METRICS:
        for k in ["Mean Combined", "Mean Min", "Mean Max"]:
            agg[f"{k} {m}"] = "median"
    agg.update({"MedianFirst Chunk (s)": "median", "First AnswerToken (s)": "median", "MedianTokens/s": "median",
                "CIF": "last", "PUE": "last", "WUE (Site)": "last", "WUE (Source)": "last", "date": "max"})
    cat = g.groupby(["Model", "length"]).agg(agg).reset_index()
    meta = g.sort_values("date").groupby("Model")[["Company", "Size", "Host", "Hardware", "ContextWindow"]].last()
    cat = cat.merge(meta, on="Model")
    cat = cat.rename(columns={
        "Mean Combined Energy (Wh)": "energy_wh", "Mean Combined Carbon (gCO2e)": "carbon_g",
        "Mean Combined Water (Site & Source, mL)": "water_ml",
        "Mean Min Energy (Wh)": "energy_wh_lo", "Mean Max Energy (Wh)": "energy_wh_hi",
        "Mean Min Carbon (gCO2e)": "carbon_g_lo", "Mean Max Carbon (gCO2e)": "carbon_g_hi",
        "Mean Min Water (Site & Source, mL)": "water_ml_lo", "Mean Max Water (Site & Source, mL)": "water_ml_hi",
        "MedianFirst Chunk (s)": "ttft_s", "First AnswerToken (s)": "first_answer_s", "MedianTokens/s": "tokens_per_s",
        "date": "measured_on"})
    cat = cat[[c for c in cat.columns if not c.startswith("Mean ")]]
    cat["output_tokens"] = cat["length"].map(LENGTH_TOKENS)
    cat["latency_s"] = cat["ttft_s"] + cat["output_tokens"] / cat["tokens_per_s"]
    cat["effort"] = cat["Model"].map(_effort)
    cat["caveat_streamed_thinking"] = cat["Model"].str.contains(STREAMED_THINKING, regex=True)
    cat["caveat_size_label"] = cat["Model"].isin(SUSPECT_SIZE)
    # Conservative correction: where thinking is streamed, the dataset times the first chunk, not the first
    # answer token, so the request duration (and footprint) is understated. Rescale by the longer duration.
    fat = cat["first_answer_s"].where(cat["caveat_streamed_thinking"], cat["ttft_s"]).fillna(cat["ttft_s"])
    adj = ((fat + cat["output_tokens"] / cat["tokens_per_s"]) / cat["latency_s"]).clip(lower=1)
    cat["thinking_adj_factor"] = adj
    for m in ["energy_wh", "carbon_g", "water_ml"]:
        for suf in ["", "_lo", "_hi"]:
            cat[f"{m}{suf}_raw"] = cat[f"{m}{suf}"]
            cat[f"{m}{suf}"] = cat[f"{m}{suf}"] * adj
    cat["latency_s"] = cat["latency_s"] * adj
    # quality: latest non-missing benchmark value per model (up to as_of)
    q = d.sort_values("date").groupby("Model")[sorted({b for v in TASKS.values() for b in v})].last()
    scores = pd.DataFrame(index=q.index)
    for t, cols in TASKS.items():
        scores[t] = q[cols].mean(axis=1, skipna=False)  # require every benchmark of the task
    scores["general"] = scores[CORE_TASKS].mean(axis=1, skipna=False)
    scores.columns = [f"q_{c}" for c in scores.columns]
    return cat.merge(scores, left_on="Model", right_index=True, how="left")
