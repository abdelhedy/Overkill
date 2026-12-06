# Cleaned dataset: data dictionary

Source: `master_environmental_dataset.csv` (59,926 rows × 109 columns). Cleaned output: **59,921 rows × 68 columns**
(57 original columns kept and renamed, 2 converted to clean types, 9 derived/flag columns added; 50 columns dropped).

Files
- `llm_env_clean_all_rows.csv`: every row with environmental values (5 empty rows removed).
- `llm_env_clean_measured_only.csv`: 37,645 rows, the same minus rows that are day-to-day copies (`is_carried_forward = True`). **Use this one for statistics and trends.**
- `clean_dataset.py`: the script that produces both files from the raw CSV.

One row = one model, on one snapshot day, answering one prompt-length scenario.

## Key relationships (verified on every row, error < 0.00001%)
- energy_wh ≈ duration × pue × (gpu_power_kw × mean GPU utilisation + non_gpu_power_kw × non_gpu_util)
- carbon_g = energy_wh × cif_kgco2e_per_kwh
- water_site_ml = energy_wh / pue × wue_site_l_per_kwh; water_source_ml = energy_wh × wue_source_l_per_kwh; water_ml = site + source
- *_low / *_high use the min / max GPU-utilisation assumption; the main value is their mean.

So only the latency columns (and benchmarks) are measured. Power, utilisation, PUE, CIF and WUE are **assumptions assigned by host and size class**.

## Kept columns

### Identity and scenario
| Column | Original | Meaning | Missing |
|---|---|---|---|
| date | SnapshotDate | Day of the measurement (ISO format) | 0% |
| model | Model | Model and setting (e.g. "GPT-5 (high)" = GPT-5 at high reasoning effort). "Gemini 2.5 Pro (AI_Studio)" merged into "(AI Studio)" | 0% |
| api_id | API ID | Provider's API identifier (several settings share one id) | 0% |
| company | Company | Model developer (8) | 0% |
| size_class | Size | Dataset's size tier: Nano, Micro, Small, Medium, Large. Sets the assumed GPU utilisation | 0% |
| hardware | Hardware | Accelerator assumed (DGX H200/H100, DGX A100, DGX H800, TPU v6e) | 0% |
| host | Host | Where the model is served (Azure, AWS, Anthropic, Google, xAI, DeepSeek). Sets PUE, CIF and WUE | 0% |
| output_tokens | Query Length | Answer length of the scenario: 300, 1,000, 1,500 or 2,000 tokens | 0% |
| context_window_tokens | ContextWindow | Max context window, converted from text ("128k", "1m") to a number | 0% |

### Infrastructure assumptions (inputs of the footprint formula)
| Column | Original | Meaning | Unit |
|---|---|---|---|
| gpu_power_kw | GPUs Power Draw | Rated power of the GPU node | kW |
| gpu_util_max / gpu_util_min | Max / Min GPU Power Utilization | Share of node GPU power attributed to one request (high / low scenario) | fraction |
| non_gpu_power_kw | Non-GPUs Power Draw | CPU, memory, network power of the node | kW |
| non_gpu_util | Non-GPU Power Utilization | Share of non-GPU power attributed to one request | fraction |
| pue | PUE | Power Usage Effectiveness of the data centre (total / IT energy) | ratio |
| cif_kgco2e_per_kwh | CIF | Carbon intensity of the electricity | kgCO₂e/kWh |
| wue_site_l_per_kwh | WUE (Site) | On-site cooling water per kWh of IT energy | L/kWh |
| wue_source_l_per_kwh | WUE (Source) | Water used to generate the electricity | L/kWh |

### Measured performance
| Column | Original | Meaning |
|---|---|---|
| ttft_p5_s … ttft_p95_s (5 columns) | P5/P25/Median/P75/P95 First Chunk (s) | Time to first streamed chunk, by percentile, in seconds. All five are used by the footprint formula, so they are kept |
| tps_p5 … tps_p95 (5 columns) | P5…P95 Tokens/s | Output speed (tokens per second), by percentile. Thousands separators ("1,079") fixed |
| first_answer_token_s | First AnswerToken (s) | Time to the first *answer* token. Differs from the first chunk only when the model streams its thinking first (Claude 3.7/4.x, Grok 3 mini Reasoning) |

### Footprint per query (targets)
| Column | Original | Meaning | Unit |
|---|---|---|---|
| energy_wh, energy_wh_low, energy_wh_high | Mean Combined / Min / Max Energy (Wh) | Energy per query: central, low and high utilisation scenarios | Wh |
| energy_wh_std | Std Combined Energy (Wh) | Spread of the estimate across the latency distribution (median 21% of the mean) | Wh |
| carbon_g, carbon_g_low, carbon_g_high, carbon_g_std | Mean Combined / Min / Max, Std Combined Carbon | Same for carbon | gCO₂e |
| water_ml, water_ml_low, water_ml_high, water_ml_std | Mean Combined / Min / Max, Std Combined Water (Site & Source) | Same for total water | mL |
| water_site_ml | Mean Combined Water (Site, mL) | Cooling water at the data centre (~6% of total) | mL |
| water_source_ml | Mean Combined Water (Source, mL) | Water used to produce the electricity (~94% of total) | mL |

### Quality benchmarks (fractions 0–1 unless noted; "--" placeholders turned into empty cells)
| Column | Original | What it measures | Missing |
|---|---|---|---|
| aa_intelligence_index | Artificial Analysis Intelligence Index | Composite capability score (0–100). **Rescaled on 7 Jan 2026**: compare only within one `aa_index_version` | 26.6% |
| aa_omniscience_index | ArtificialAnalysisOmniscience Index | Knowledge reliability: rewards correct answers, penalises hallucinations (−100 to 100). Unicode minus "−" fixed: a naive import loses all negative values | 42.6% |
| aa_omniscience_accuracy | AA-OmniscienceAccuracy | Share of knowledge questions answered correctly | 48.1% |
| aa_non_hallucination_rate | AA-OmniscienceNon-HallucinationRate | How often the model abstains instead of inventing an answer | 59.7% |
| gdpval_aa | GDPval-AA | Real-world professional work tasks | 55.9% |
| mmlu_pro | MMLU-Pro | General knowledge and reasoning (being phased out, but 57 of 61 current models have it) | 79.4% |
| gpqa_diamond | GPQA Diamond | Graduate-level science questions | 15.9% |
| hle | Humanity's Last Exam | Very hard expert questions | 16.5% |
| aime_2025 | AIME 2025 | Competition maths | 30.1% |
| livecodebench | LiveCodeBench | Coding problems | 16.5% |
| scicode | SciCode | Scientific coding | 16.3% |
| terminal_bench_hard | Terminal-Bench Hard | Agentic coding in a terminal | 21.0% |
| ifbench | IFBench | Following precise instructions | 26.0% |
| aa_lcr | AA-LCR | Reasoning over long documents | 18.7% |
| tau2_bench_telecom | τ²-Bench Telecom | Agents using tools in a customer-service setting | 16.9% |
| mmmu_pro | MMMU-Pro | Visual reasoning (images). Only relevant for vision use cases | 59.8% |

Missing benchmark values mostly mean "older model, not evaluated". They are not random, so do not fill them with zeros or averages.

## Added columns (derived or flags)
| Column | How it is built | Why |
|---|---|---|
| latency_s | energy_wh / (pue × mean power) × 3.6 | Request duration the footprint is based on (≈ TTFT + output_tokens / tokens per s) |
| reasoning_effort | From the model name: minimal, low, medium, high, or default | Effort is the biggest lever within a model |
| is_reasoning_model | Name rules (o-series, R1, "Reasoning", "Thinking", GPT-5 low/medium/high, Grok 4, Gemini 2.5…) | Separates thinking models |
| flag_streamed_thinking | Claude 3.7/4.x and Grok 3 mini Reasoning | Their footprint is under-counted ×2–3 because thinking time is not timed |
| flag_size_label_suspect | Llama 4 Maverick/Scout ("Micro"), Claude 3/3.5 Haiku and Gemini 2.5 Flash ("Large") | Size label sets assumed power, so their footprint is uncertain |
| coef_regime | Before / from 26 Oct 2025 | CIF and WUE were changed that day for AWS, Anthropic and Azure (water +43% overnight). Do not read as a trend |
| aa_index_version | Before / from 7 Jan 2026 | Intelligence index rescaling |
| is_carried_forward | Same energy, speed and TTFT as the previous day for that model and length | Values frozen from about 18 May 2026 (22,276 rows, 37%) |
| is_duplicate_key | More than one row for the same day, model and length | 501 groups, mostly DeepSeek V3 on DeepSeek; values differ, so average them before analysis |

## Dropped columns (50) and why
| Columns | Count | Reason |
|---|---|---|
| length | 1 | Exact 1-to-1 label of output_tokens (Short = 300, Medium = 1,000, Long = 1,500, Extra Long = 2,000) |
| Energy / Carbon / Water of 1B, 50B, 100B prompts | 9 | Per-query value × scale only. The 100B energy column is also wrong (10× too small on 92% of rows) |
| Atlantic Flight, Gasoline Car, Household, University, Olympic Pool, People Drinking Water equivalents (1B/50B/100B) | 18 | Communication conversions of the per-query values. Inconsistent: the flight factor changes in Nov 2025, units are mislabelled, and the 100B household/university columns inherit the 10× error. Recompute them yourself for a presentation |
| Mean Min / Max Water (Site) and (Source) | 4 | Equal to energy_low/high × the same factors; the total low/high is kept |
| Std Min / Max (Energy, Carbon, 3 waters) | 10 | Spread under the low/high scenarios; proportional to the kept Std Combined |
| Std Combined Water (Site) and (Source) | 2 | Proportional to water_ml_std |
| Chatbot Arena | 1 | 100% empty |
| APEX-Agents-AA | 1 | 99.8% empty, 3 distinct values |
| AIME 2024 | 1 | 89.8% empty; replaced by AIME 2025 |
| HumanEval | 1 | 90.6% empty and saturated (median 0.92 for the models that have it) |
| Math 500 | 1 | 89.6% empty and saturated (median 0.87); replaced by AIME 2025 |
| CritPt (Physics Reasoning) | 1 | Almost no signal: 6 distinct values between 0 and 0.07, 42% empty |
| SnapshotDate, ContextWindow | (converted, not counted) | Replaced by date and context_window_tokens (same information, clean types) |
| (dropped rows) | 5 rows | No environmental values at all |
