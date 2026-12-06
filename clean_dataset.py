"""Step 1 of the EcoRoute pipeline: clean the MindShift challenge dataset.
Drops redundant/broken columns, fixes formats, renames columns, adds documented flags (see docs/DATA_DICTIONARY.md).
Usage: python clean_dataset.py data/master_environmental_dataset.csv data/
Writes data/llm_env_clean_all_rows.csv (the official input of ecoroute/catalog.py) and llm_env_clean_measured_only.csv.
"""
import sys, re, os
import numpy as np, pandas as pd

def clean(src: str) -> pd.DataFrame:
    raw = pd.read_csv(src, low_memory=False)
    n_raw = len(raw)

    TEXT = ["SnapshotDate", "Model", "API ID", "Company", "Size", "Hardware", "Host", "length", "ContextWindow"]
    def num(s):
        s = s.astype(str).str.replace(",", "", regex=False).str.replace("−", "-", regex=False).str.strip()
        pct = s.str.endswith("%"); v = pd.to_numeric(s.str.rstrip("%"), errors="coerce"); v[pct] = v[pct] / 100
        return v
    for c in raw.columns:
        if c not in TEXT and not pd.api.types.is_numeric_dtype(raw[c]):
            raw[c] = num(raw[c])

    KEEP = {  # original column -> clean name
        "Model": "model", "API ID": "api_id", "Company": "company", "Size": "size_class", "Hardware": "hardware", "Host": "host",
        "Query Length": "output_tokens",
        "GPUs Power Draw": "gpu_power_kw", "Max GPU Power Utilization": "gpu_util_max", "Min GPU Power Utilization": "gpu_util_min",
        "Non-GPUs Power Draw": "non_gpu_power_kw", "Non-GPU Power Utilization": "non_gpu_util",
        "PUE": "pue", "CIF": "cif_kgco2e_per_kwh", "WUE (Site)": "wue_site_l_per_kwh", "WUE (Source)": "wue_source_l_per_kwh",
        "First AnswerToken (s)": "first_answer_token_s",
        "P5First Chunk (s)": "ttft_p5_s", "P25First Chunk (s)": "ttft_p25_s", "MedianFirst Chunk (s)": "ttft_median_s",
        "P75First Chunk (s)": "ttft_p75_s", "P95First Chunk (s)": "ttft_p95_s",
        "P5Tokens/s": "tps_p5", "P25Tokens/s": "tps_p25", "MedianTokens/s": "tps_median", "P75Tokens/s": "tps_p75", "P95Tokens/s": "tps_p95",
        "Mean Combined Energy (Wh)": "energy_wh", "Mean Min Energy (Wh)": "energy_wh_low", "Mean Max Energy (Wh)": "energy_wh_high", "Std Combined Energy (Wh)": "energy_wh_std",
        "Mean Combined Carbon (gCO2e)": "carbon_g", "Mean Min Carbon (gCO2e)": "carbon_g_low", "Mean Max Carbon (gCO2e)": "carbon_g_high", "Std Combined Carbon (gCO2e)": "carbon_g_std",
        "Mean Combined Water (Site & Source, mL)": "water_ml", "Mean Min Water (Site & Source, mL)": "water_ml_low",
        "Mean Max Water (Site & Source, mL)": "water_ml_high", "Std Combined Water (Site & Source, mL)": "water_ml_std",
        "Mean Combined Water (Site, mL)": "water_site_ml", "Mean Combined Water (Source, mL)": "water_source_ml",
        "Artificial Analysis Intelligence Index": "aa_intelligence_index",
        "ArtificialAnalysisOmniscience Index": "aa_omniscience_index", "AA-OmniscienceAccuracy": "aa_omniscience_accuracy",
        "AA-OmniscienceNon-HallucinationRate": "aa_non_hallucination_rate",
        "GDPval-AA": "gdpval_aa", "MMLU-Pro (Reasoning & Knowledge)": "mmlu_pro", "GPQA Diamond (Scientific Reasoning)": "gpqa_diamond",
        "Humanity's Last Exam (Reasoning & Knowledge)": "hle", "AIME 2025 (Competition Math)": "aime_2025",
        "LiveCodeBench (Coding)": "livecodebench", "SciCode (Coding)": "scicode",
        "Terminal-Bench Hard (Agentic Coding & Terminal Use)": "terminal_bench_hard", "IFBench (Instruction Following)": "ifbench",
        "AA-LCR (Long Context Reasoning)": "aa_lcr", "𝜏²-Bench Telecom (Agentic Tool Use)": "tau2_bench_telecom",
        "MMMU-Pro (Visual Reasoning)": "mmmu_pro",
    }
    df = pd.DataFrame({"date": pd.to_datetime(raw["SnapshotDate"]).dt.date})
    for o, n in KEEP.items():
        df[n] = raw[o]
    cw = raw["ContextWindow"].str.lower().str.replace("k", "e3").str.replace("m", "e6")
    df.insert(df.columns.get_loc("output_tokens") + 1, "context_window_tokens", pd.to_numeric(cw).astype(int))

    # fixes
    df["model"] = df["model"].replace({"Gemini 2.5 Pro (AI_Studio)": "Gemini 2.5 Pro (AI Studio)"})
    n_missing = df["energy_wh"].isna().sum()
    df = df.dropna(subset=["energy_wh"]).copy()

    # derived, documented
    df["latency_s"] = df["energy_wh"] / (df["pue"] * (df["gpu_power_kw"] * (df["gpu_util_max"] + df["gpu_util_min"]) / 2
                                                       + df["non_gpu_power_kw"] * df["non_gpu_util"])) * 3.6
    def effort(m):
        for e in ["minimal", "low", "medium", "high"]:
            if f"({e})" in m: return e
        return "default"
    df["reasoning_effort"] = df["model"].map(effort)
    R = r"\((?:high|medium|low)\)|Reasoning|Thinking|^o\d|R1|Grok 4|Gemini 2\.5|Speciale|GPT-5\.1 \(high\)"
    df["is_reasoning_model"] = df["model"].str.contains(R, regex=True) & df["reasoning_effort"].ne("minimal")
    df["flag_streamed_thinking"] = df["model"].str.contains(r"^(?:Claude (?:3\.7|4)|Grok 3 mini Reasoning)", regex=True)
    df["flag_size_label_suspect"] = df["model"].isin(["Llama 4 Maverick", "Llama 4 Scout", "Claude 3 Haiku", "Claude 3.5 Haiku", "Gemini 2.5 Flash (Vertex)"])
    df["coef_regime"] = np.where(pd.to_datetime(df["date"]) < "2025-10-26", "pre_2025-10-26", "current")
    df["aa_index_version"] = np.where(pd.to_datetime(df["date"]) < "2026-01-07", "pre_2026-01-07", "from_2026-01-07")
    df = df.sort_values(["model", "output_tokens", "date"]).reset_index(drop=True)
    key = ["energy_wh", "tps_median", "ttft_median_s"]
    prev = df.groupby(["model", "output_tokens"])[key].shift()
    df["is_carried_forward"] = (df[key].values == prev.values).all(axis=1)
    df["is_duplicate_key"] = df.duplicated(["date", "model", "output_tokens"], keep=False)
    print("raw", n_raw, "dropped missing", n_missing, "clean", len(df), "cols", df.shape[1])
    return df


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "data"
    os.makedirs(out, exist_ok=True)
    df = clean(src)
    df.to_csv(f"{out}/llm_env_clean_all_rows.csv", index=False)
    fresh = df[~df["is_carried_forward"]]
    fresh.to_csv(f"{out}/llm_env_clean_measured_only.csv", index=False)
    print("measured-only", len(fresh))
    (df.isna().mean() * 100).round(1).to_csv(f"{out}/_missing_pct.csv")
