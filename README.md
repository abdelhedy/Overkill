# Overkill

**Right-size your LLM for your project: keep the quality you need, drop the carbon and water you don't.**

Most people use one flagship model for everything. But a Django API needs a strong *coder*, not a model that is also
top at visual reasoning and maths. Overkill is a local desktop app: point it at your project folder (and optionally
paste the prompt you're about to send). It works out which capabilities the project actually needs, then picks the
lowest-footprint model that keeps **≥ 95% of your current model's benchmark score on every needed capability**, using
the challenge dataset's energy, carbon, water and benchmark columns. It also shows the *over-provisioning factor*
(how many times more footprint your current model uses than the project needs) and the strengths you are paying for
but not using. No API key, no internet, your files never leave your machine.

**Demo video:** [Overkill_demo.mp4](Overkill_demo.mp4)

![Overkill project advisor](docs/project_advisor.png)

### Documents attached to the prompt
You can also attach the files you would send with your prompt (images, PDFs, Word, slides, code, data). They are
read locally and change what the model must be able to do: an image or a scanned PDF requires *visual* skills, a
document above ~20k tokens requires *long documents*, and the text inside is read with the same cues as the project
(equations → maths, molecules → science). Example: a Django project alone → switch to o3 (−83% CO₂); the same
project with a screenshot attached → keep GPT-5 (high), because o3 is below the floor on visual reasoning.

![Attachment changes the recommendation](docs/attachment_demo.png)

### Task complexity with a local SLM
Rules see *what* a project contains, not *how hard* the task is: `import numpy` for a quick plot and for a custom
optimiser look the same. Overkill therefore asks a **small language model running on your machine** (Qwen2.5 1.5B via
[Ollama](https://ollama.com), no API key, nothing leaves the laptop) to read the prompt, attachment excerpts and a
short project summary (file types, main imports, README start) and return a **level per skill** (0 not needed, 1 minor,
2 important, 3 core; e.g. coding 3 + maths 1 → 75% / 25%), a **complexity from 1 to
5** with a one-line reason, and the expected answer length (`overkill/slm.py`).

| Complexity | Example | Quality floor kept on every needed skill |
|---|---|---|
| 1–2 trivial / easy | "plot data.csv", "fix this typo" | 85% |
| 3 standard | "add an endpoint with tests" | 95% |
| 4–5 hard / expert | "derive and implement a custom optimiser" | 100% |

The floor mapping is a policy choice (benchmarks are hard tests; on easy tasks smaller models are near their ceiling),
shown in the app and switchable off. SLM skills are blended with the rule profile; the rules still show their
evidence. If Ollama is not running, the app falls back to the rules only.

```bash
docker compose up -d              # Ollama on localhost:11434, pulls qwen2.5:1.5b once (kept in a volume)
# or without Docker: ollama pull qwen2.5:1.5b
streamlit run app.py              # the sidebar checkbox "Use the local SLM" is on by default
```
The app reaches Ollama at `OLLAMA_URL` (default `http://localhost:11434`) and uses the model in `OVERKILL_SLM`
(default `qwen2.5:1.5b`). If you start Ollama with `docker run` yourself, publish the port (`-p 11434:11434`).

**Evaluation** (`evaluation/evaluate_slm.py`, or `colab/slm_evaluation.ipynb` on free Colab): complexity against
public questions with known difficulty (MATH levels 1–5 → Spearman; ARC-Easy vs Challenge and GSM8K vs AIME → AUC),
skills on the same 579 real projects next to the rules, and the SLM's own energy per call with CodeCarbon, compared
with the ~19 Wh saved by one GPT-5 (high) → o3 switch.

Results (`python evaluation/evaluate_slm.py --limit 40 --projects 150`, Qwen2.5 1.5B on CPU in Docker, prompt and
mapping frozen; `results/slm_summary.json`, per item in `results/slm_complexity.csv` and `results/slm_skills.csv`):

| Complexity test (40 items per group) | Result |
|---|---|
| MATH levels 1–5: Spearman | 0.23 (mean complexity 2.75 / 2.33 / 2.88 / 3.28 / 3.30) |
| ARC-Easy vs ARC-Challenge: AUC | 0.47 |
| GSM8K vs AIME: AUC | 0.74 |

| Skills on 150 real projects (P / R) | Rules | SLM, any level | SLM, level ≥ 2 |
|---|---|---|---|
| Coding (150 projects) | 1.00 / 1.00 | 1.00 / 0.97 | 1.00 / 0.96 |
| Visual (19) | 0.39 / 0.68 | 1.00 / 0.05 | – / 0.00 |
| Maths (10) | 0.20 / 0.40 | 0.15 / 0.70 | 0.29 / 0.70 |
| Science (18) | 0.50 / 0.39 | 0.25 / 0.89 | 0.21 / 0.33 |

Cost: 4.9 s and 0.026 Wh per call (CodeCarbon estimate), about 750× less than the 19.3 Wh one switch saves.

**What this shows, honestly:** the SLM adds recall where the rules are weakest (science 0.89 vs 0.39, maths 0.70 vs
0.40) for a negligible energy cost, but it over-flags science and maths, which costs savings. It almost never sees
*visual* from a text summary, so the rules keep that job. Complexity separates large gaps (grade-school vs competition
maths) but not small ones (ARC-Easy vs Challenge is at chance) and rarely says 5, so the complexity → floor mapping is
coarse. Reduced run (150 of 579 projects; maths has only 10 positives), so per-skill numbers are noisy.

## Target users
Developers and students choosing which model to use for a given project; team leads setting a default model per
repository; sustainability leads who want evidence that a smaller model is enough.

## Target, success metric and baseline
- **Target (decision):** which model to use for this project.
- **Baseline:** "always my flagship" (GPT-5 (high) by default; Claude 4.5 Sonnet and Gemini 2.5 Pro also tested).
- **Success metric:** % carbon and water saved per query **while every truly needed capability keeps ≥ 95% of the
  baseline's score** ("meets floor"). We also report the share of projects where the floor is met.
- **Comparator:** a capability-blind picker (cheapest model keeping ≥ 95% of the baseline's *overall* score).

## Results: project advisor
26 labelled sample projects (16 dev, used while writing the rules; 10 **held-out**, written afterwards and evaluated
once without changing the rules). Scripts: `evaluation/`.

**Does it read projects correctly?** (needed capabilities, per capability)

| Set | Precision | Recall | Exact match (all needs right) |
|---|---|---|---|
| Dev (rules tuned on it) | 1.00 | 1.00 | 16/16 |
| **Held-out** | **0.80** | **0.89** | **5/10** |

Held-out errors: missed *agents* in a Discord bot and *science* in a chemistry lab (under-detection), and flagged
*visual* for a Kaggle project and a mobile app (over-detection, which only costs savings, never quality).

**End to end** (recommend from the *predicted* profile, judge quality on the *true* needs), baseline GPT-5 (high):

| | Carbon saved | Water saved | Projects meeting the quality floor |
|---|---|---|---|
| Capability-blind comparator | 83% | 83% | 4/10 held-out (5/16 dev) |
| **Overkill, held-out** | **43%** | **43%** | **9/10** |
| Overkill, dev | 62% | 64% | 16/16 |
| Overkill with perfect profiling (upper bound) | 64% | 65% | 10/10 |

The comparator saves more only because it silently drops quality on the skills the project needs (e.g. maths at 94%
of baseline for a statistics homework). Baseline Claude 4.5 Sonnet: Overkill saves 64% carbon / 78% water on held-out
(9/10 meet floor). Baseline Gemini 2.5 Pro: already efficient, ≈ 0–1% savings, and the tool says "keep it".
The single miss (Discord bot) is fixed by typing the prompt: with "Let the agent call our function tools and run
multi-step actions", the *agents* need is added and the pick keeps the floor.

### Independent test on 579 real open-source projects
The synthetic projects were written by the same team that wrote the rules, so we also ran a test we could not shape.
**Protocol** (pre-registered in `evaluation/PROTOCOL_real.md` before any prediction): random samples from the full
PyPI index (958,614 projects), source downloaded as published; 85% link to a GitHub repository. **Labels come from the
"Topic" tags chosen by each package's own authors** (e.g. *Image Recognition* → visual, *Mathematics* → maths,
*Physics/Bio-Informatics/Astronomy* → science). Sample A: 93 projects (seed 42). Sample C: 486 fresh projects
(seed 7): 400 purely random + 86 more from the same random stream to reach 50 per skill. Rules frozen, each run once.
Every project, its tags, what Overkill detected and recommended: `results/real_projects_tracking.csv`.

| | Projects | Carbon saved | Water saved | Quality floor met | Visual P / R | Maths P / R | Science P / R |
|---|---|---|---|---|---|---|---|
| Sample A | 93 | 52% | 52% | 88% | 0.41 / 0.73 | 0.50 / 0.73 | 0.33 / 0.07 |
| Sample C (fresh) | 486 | 53% | 53% | 89% | 0.29 / 0.68 | 0.31 / 0.52 | 0.52 / 0.30 |
| C, random part only | 400 | 56% | 56% | 94% | 0.13 / 0.61 | 0.19 / 0.53 | 0.38 / 0.29 |
| **All** | **579** | **53%** | **53%** | **89%** | 0.31 / 0.69 | 0.35 / 0.57 | 0.50 / 0.26 |

Baseline GPT-5 (high), 95% floor. Coding is detected in every project (precision and recall 1.00). P = precision is a
lower bound, because authors often do not tag every topic. "Floor met" = the pick keeps ≥ 95% of the baseline's
benchmark score on every author-tagged need.

**What this shows, honestly:** on real code the profiler is much weaker than on our synthetic projects. It misses
most *science* (it reads scientific code as maths) and over-detects *visual* and *maths* (e.g. packages that ship
images). Over-detection only costs savings: in 197 of 579 projects it keeps GPT-5 (high), mostly for that reason.
Under-detection costs quality, but the 64 misses are near misses: the pick keeps 86–95% (median 94%) of the baseline
on the missed skill, against a 95% floor. These are the v2 fixes, and any fix must be scored
on a fresh random sample.

## Results: single-prompt router (second page of the app)
Baseline always GPT-5 (high), quality floor 95%, 1,000-token answers, one task per prompt.

| Task | Overkill pick | Carbon saved | Worst case* | Water saved | Quality kept |
|---|---|---|---|---|---|
| Coding | o3 | 83% | 79% | 83% | 99% |
| Maths | o4-mini (high) | 85% | 82% | 85% | 97% |
| Science & hard reasoning | GPT-5 (medium) | 47% | 37% | 47% | 96% |
| Knowledge Q&A | Gemini 2.5 Flash (Vertex) | 95% | 95% | 98% | 95% |
| Writing & instruction following | GPT-5 mini (medium) | 87% | 85% | 87% | 97% |
| Long documents | GPT-5 (medium) | 47% | 37% | 47% | 96% |
| Agents & tool use | Grok 3 mini Reasoning (high) Fast | 86% | 83% | 91% | 106% |

\*Worst case = pick at the dataset's high-power scenario vs baseline at its low-power scenario.

- **Workloads** (developer team, students, business office): about **79% less carbon and 80% less water**, rising to
  **84–85%** with a 30% shorter-answer policy, while every task keeps ≥ 95% quality.
- **Why task-aware routing matters:** "always the lowest-carbon model" saves 99.5% but keeps only 26% of quality;
  "one eco model for everything" meets the floor on only 4 of 7 tasks; task-aware Overkill meets it on 7 of 7.
- **Out-of-time check:** choosing with data up to 31 Mar 2026 and scoring on the latest measurements, all 8 picks
  are still available, still meet the quality floor, and still save 44–95% carbon.
- **Honest limit:** if your baseline is already efficient (e.g. Gemini 2.5 Pro), savings are small (≈ 4% on average).
  The tool says so rather than forcing a switch.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
docker compose up -d                 # optional: local SLM (Ollama + qwen2.5:1.5b); without it the app uses the rules only
streamlit run app.py                 # opens http://localhost:8501 in your browser, fully offline
```
Click **Browse…** (or paste a path) to choose a project folder. The "Single prompt router" page is in the sidebar.

Reproduce the cleaned dataset, the catalog and every result from the raw challenge file (one pipeline):

```bash
cp /path/to/master_environmental_dataset.csv data/                # not shipped: organisers' file
python run_evaluation.py data/master_environmental_dataset.csv   # master -> data/llm_env_clean_all_rows.csv -> data/catalog.csv -> results/*.csv
# or step 1 alone: python clean_dataset.py data/master_environmental_dataset.csv data/
python evaluation/make_sample_projects.py  /tmp/dev      && python evaluation/evaluate_profiler.py /tmp/dev dev
python evaluation/make_heldout_projects.py /tmp/heldout  && python evaluation/evaluate_profiler.py /tmp/heldout heldout
pytest -q                                                          # engine, profiler and both app pages
```

Optional: train the prompt classifier (needs internet to Hugging Face; ~10 min on a laptop CPU or free Colab):
```bash
pip install -r requirements-train.txt
python train_prompt_classifier.py     # writes models/prompt_classifier.joblib; the app picks it up automatically
```
It labels prompts from public datasets already tagged by task (HumanEval/MBPP = coding, GSM8K/MATH = maths, SciQ/ARC =
science, TriviaQA = knowledge, IFEval = writing, arXiv abstracts = long documents, xLAM = agents, VQAv2 = visual),
embeds them with MiniLM and fits logistic regression. It reports macro-F1 and a leave-one-source-out test. Without
the trained file the app uses transparent keyword rules. *Not yet trained in this repository: our build machine
had no Hugging Face access.*

## How it works

```
master_environmental_dataset.csv   (59,926 rows × 109 columns, challenge data)
        │  clean_dataset.py      step 1: parse formats, fix names, drop broken/redundant columns, rename to 66
        ▼                        documented columns + flags (docs/DATA_DICTIONARY.md)
data/llm_env_clean_all_rows.csv   ← the single source of truth; everything below reads only this file
        │  overkill/catalog.py   step 2: average duplicates, drop carried-forward rows, last 14 days of genuine
        ▼                        measurements, task scores from matching benchmarks, streamed-thinking correction
data/catalog.csv  (61 models × 4 answer lengths)
        │  overkill/recommend.py constraints: quality floor, latency, hosts, no burden shifting → minimise impact
        ▼
app.py (project advisor)        ← overkill/profiler.py   project folder → capability weights + evidence
pages/2_Single_prompt_router.py ← overkill/prompt_model.py prompt → capabilities (trained model or keyword rules)
        │  recommend_profile(): every needed capability ≥ floor × baseline, no burden shifting, minimise impact
        │
overkill/evaluate.py → results/*.csv  (per task, workloads, comparators, time split)
```

**Task → benchmarks:** coding = LiveCodeBench, SciCode, Terminal-Bench Hard · maths = AIME 2025 · science & hard
reasoning = GPQA Diamond, Humanity's Last Exam · knowledge = MMLU-Pro · writing = IFBench · long documents = AA-LCR ·
agents = τ²-Bench Telecom · visual = MMMU-Pro · general = mean of the seven text capabilities.

**Project profiler (overkill/profiler.py):** scans file types and sizes (code, notebooks, images, PDFs, docs),
library imports (e.g. `torchvision`/`cv2` → visual, `sympy`/`scipy.stats` → maths, `langchain`/tool schemas → agents,
`rdkit`/`biopython` → science) and long documents. Strong library imports guarantee a minimum weight; writing is
counted only from authored documents. Capabilities with weight ≥ 12% are "needed". Prompt and project are blended
(40% prompt by default). Every decision shows its evidence in the app.

**Footprint (from the dataset):** energy = duration × power × PUE; carbon = energy × grid intensity;
water = energy × (site WUE / PUE + source WUE). Duration = time to first token + tokens / throughput.

**Design choices we can defend**
- *No burden shifting:* a pick is never worse than the baseline on carbon, water or energy.
- *Conservative correction:* for models that stream their thinking (Claude 3.7/4.x, Grok 3 mini Reasoning) the
  dataset times the first chunk, not the first answer token, which hides thinking time. We scale their footprint
  up by 2–3× so the tool cannot "win" by exploiting a measurement gap.
- *Uncertainty:* every result shows the min/max power scenarios from the dataset.

## Limitations
Footprints are modelled from latency and assumed hardware, PUE and grid factors, not metered. Public benchmarks are
a proxy for quality on your own prompts; set a higher floor for critical work. Size labels for a few models look
wrong in the source data (see DATA.md). The project profiler is rule-based: on held-out projects it misses about 1 need in 9
(recall 0.89), so for critical work type your prompt or raise the floor. On 579 real PyPI projects (labels from their authors) science recall is 0.26 and
visual/maths precision is low; see the independent test above. Benchmarks for visual exist for fewer models.
The local SLM's complexity score is coarse (see its evaluation above), so the floor it sets is a rough guide; untick
"Set the quality floor from task complexity" to keep a fixed floor.

## Repository layout
`app.py` project advisor · `pages/` single-prompt router · `overkill/` engine (`attachments.py` reads attached documents) · `evaluation/` profiler
evaluation · `train_prompt_classifier.py` optional classifier · `run_evaluation.py` reproduces results · `results/` outputs ·
`tests/` · `docker-compose.yml` local SLM (Ollama) · `Overkill_demo.mp4` demo video · `DATA.md` data disclosure and audit ·
`PRESENTATION.md` talk outline · `LICENSE` (MIT)
