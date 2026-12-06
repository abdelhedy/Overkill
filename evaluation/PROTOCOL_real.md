# Independent test on real projects (pre-registered before any prediction was run)

Written 2026-12-06 02:45 UTC, before sampling or running the profiler. Rules in overkill/ are frozen (no changes after results).

## Sample A: real open-source packages from PyPI (labels set by their authors)
- Population: every project on the PyPI simple index (958,614 names).
- Random sample with seed 42; keep a project if its latest release has an sdist (.tar.gz) under 20 MB and at least
  one "Topic ::" trove classifier. Stop at 60 projects.
- Labels = trove classifiers chosen by each package's own authors, mapped BEFORE seeing predictions:
  - coding: always true (every package is a code project)
  - visual: Topic :: Scientific/Engineering :: Image Recognition | Image Processing ;
            Topic :: Multimedia :: Graphics :: (any) ; Topic :: Multimedia :: Video (any). (Plotting/Visualization excluded: making charts needs code, not image understanding.)
  - math: Topic :: Scientific/Engineering :: Mathematics
  - science_reasoning: Topic :: Scientific/Engineering :: Chemistry | Physics | Bio-Informatics | Astronomy |
            Atmospheric Science | Medical Science Apps.
  - Other capabilities (agents, writing, long docs, knowledge) cannot be labelled from classifiers and are not scored.
- Scoring only on the 4 labelled capabilities: precision, recall per capability; end-to-end quality floor met
  (recommend from predicted needs, check pick vs GPT-5 (high) on the labelled true needs) and carbon saved.
- Known limitation: classifiers are incomplete (an author may not tag Mathematics), so measured precision is a lower bound.

## Sample B: the team's own project folders (labelled by the owner before the app is run on them)
- Owner sends folder -> needs labels first; profiler is then run once per folder; all 8 capabilities scored.

## Amendment 1 (02:50 UTC, still before any prediction was run)
The random 60 contain only 3 maths, 3 visual, 2 science positives: too few to measure recall. Sample A2 continues the
SAME seeded random stream (skipping A's 60) and keeps only projects with >= 1 of visual/math/science classifiers,
until each of the three has >= 12 positives. Precision is scored on A + A2; recall per capability on A + A2.

## Amendment 2 (02:50 UTC, before running anything on the new sample): larger fresh sample C
Same labelling rules and frozen code. New seed (7), excluding the 93 projects of A/A2. Take 400 random projects
meeting the A criteria, then continue the same stream keeping only visual/math/science-tagged projects until each
has >= 50 positives (cap: 300,000 names scanned). Report A+A2 and C separately and combined. Each project's source
link (GitHub URL from its PyPI metadata when present), author tags, predicted needs and recommended model are listed
in results/real_projects_tracking.csv.
