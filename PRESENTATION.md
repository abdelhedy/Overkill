# EcoRoute: presentation outline (8 slides, ~5 minutes)

1. **Problem.** People use one flagship model for everything. In the challenge dataset, GPT-5 (high) emits about
   7.9 gCO₂e and 107 mL of water per 1,000-token answer, while a model that is just as good at *coding* (o3) emits
   1.4 g and 19 mL. A Django API does not need a model that is also top at maths, visual reasoning and agents:
   that unused capability is paid for in carbon and water on every query. (OpenRouter's public rankings show usage
   concentrated on a few flagship models, so the default choice matters at scale.)
2. **Target users.** Developers and students choosing a model for a project; team leads setting a default model per
   repository; sustainability leads who need evidence a smaller model is enough.
3. **Target, metric, baseline.** Decision: which model for this project. Baseline: "always my flagship"
   (GPT-5 (high); also Claude 4.5 Sonnet, Gemini 2.5 Pro). Metric: % carbon and water saved per query while every
   truly needed capability keeps ≥ 95% of the baseline's benchmark score, and the share of projects meeting that floor.
4. **Approach.** (a) Clean the dataset (frozen rows, coefficient change, hidden thinking time). (b) Map benchmark
   columns to 8 capabilities (coding, maths, science, knowledge, writing, long docs, agents, visual). (c) Read the
   project folder: file types, library imports, long documents → capability weights with evidence; blend the prompt.
   (d) Pick the lowest-footprint model meeting the floor on every needed capability, never worse on any impact.
5. **Architecture.** Dataset → catalog.csv (61 models × 4 lengths) → profiler + prompt detector → constrained
   recommender → local Streamlit desktop app (folder picker) + evaluation scripts. Optional trained prompt
   classifier (MiniLM + logistic regression on public task-labelled prompts).
6. **Demo.** Open a Django project → needs: coding → switch GPT-5 (high) to o3: −83% CO₂, −83% water, 99% coding
   quality, baseline 5.8× over-provisioned. Open a statistics homework → coding + maths → Kimi K2 Thinking (−82%);
   the capability-blind pick (o3) would drop maths to 94% ❌. Baseline Gemini 2.5 Pro → "keep it".
7. **Results.** Profiler on 10 held-out projects: precision 0.80, recall 0.89 (dev 1.00 / 1.00, tuned). End to end
   vs GPT-5 (high): −43% carbon and water, quality floor met on 9/10 held-out projects; capability-blind comparator
   saves more (−83%) but meets the floor on only 4/10. With perfect profiling (upper bound): −64%, 10/10.
   **Independent test, 579 real open-source projects labelled by their own authors' topic tags (pre-registered, run
   once):** −53% carbon and water, quality floor met on 89%; recall visual 0.69, maths 0.57, science 0.26 (our main
   weakness, said up front).
8. **Limits and next steps.** Footprints modelled, not metered; benchmarks ≠ your prompts; synthetic labelled
   projects for the dev/held-out sets; science detection is weak on real code. Next: train the prompt classifier (script ready), evaluate on real GitHub repositories, IDE plug-in.
