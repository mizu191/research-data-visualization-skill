# research-data-visualization

A publication-grade scientific data visualization Skill for the Agentic Science
Playground challenge **科研数据可视化** (`challenge-9562cc8d`).

## What it does

Turns CSV / TSV / JSON / inline / SQLite data and a figure request into verified
comparison, correlation, trend, distribution, composition, count, and heatmap
figures:

- exact column/dictionary/task-based analysis plans without first-column guessing;
- recorded cleaning, source-row lineage, observational-unit aggregation, compatible
  wide-to-long conversion, datetime axes, and read-only SQLite SELECT/WITH queries;
- purpose × data-type chart routing with rejected alternatives;
- raw-only scatter by default, explicit pooled or per-group OLS layers, and
  per-group n/r/slope/intercept/R² with correctly undefined small-df bands;
- Welch / ANOVA / tie-corrected Kruskal–Wallis, Welch or Dunn pooled-rank post-hoc
  tests, Holm-adjusted labels, and explicit refusal of ambiguous automatic inference;
- redundant visual channels, visible missing groups, grey heatmap NA cells, and
  measured text/font/glyph/layout/artist QA;
- fixed-canvas embedded-font PDF, ≥300 dpi PNG, and editable SVG with actual hash,
  CRC, MediaBox, physical-size, and expected-text checks;
- independent numerical reconstruction for every chart family, per-figure
  statistics TSVs, captions, a case report with a data dictionary and outlier
  flags, one vector PDF collecting all figures, code snapshots, and a complete
  artifact manifest;
- relocatable replay from delivered inputs, including preserved SQLite query
  provenance and validation that cannot fall back to the original output path;
- a structured `result.json` preserving every declared output-contract field and
  honestly rejecting unresolved columns, unmet requests, or incomplete QA.

## Layout

- `SKILL.md` — Skill entry point, workflow, and decision rules.
- `scripts/run_case.py` — one-command entry point: render, validate, summarise.
- `scripts/pipeline.py` — deterministic end-to-end pipeline.
- `scripts/analysis_plan.py`, `dataio.py`, `plotting.py`, `vizkit.py` — planning,
  input/lineage, rendering, and statistical implementations.
- `scripts/visual_qa.py` — measured layout, glyph, colour, and artist audit.
- `scripts/validate.py`, `validate_figures.py` — strict result and publication-file checks.
- `scripts/test_pipeline.py` — 117 regression checks, including same-output and
  relocated replay (maintainers; about one minute).
- `references/` — output contract, chart selection, encoding, export, statistics,
  and a reuse guide with palette, journal sizes and a review checklist.
- `examples/min_example/` — a synthetic 24-row example, not a formal case result.
- `SUBMISSION.md` — task, implementation and effect statement.

## Run

```bash
python3 -B scripts/run_case.py \
  --case /input/case.json --task /input/task.md --out /app/output
```

The command prints a JSON summary and exits 0 only when both validators pass.
The steps can also be run separately:

```bash
python3 -B scripts/pipeline.py \
  --case /input/case.json --task /input/task.md --out /app/output
python3 -B scripts/validate.py --case /input/case.json --result /app/output/result.json
python3 -B scripts/validate_figures.py --result /app/output/result.json
python3 -B scripts/test_pipeline.py   # maintainers only
```

Requires only NumPy, Matplotlib, and the Python standard library.

## Outputs

Each case writes `report.md` (all figures with captions, statistics and
limitations), `data_dictionary.md`, `cleaned_data.tsv`, `data_quality.json`
(with outlier flags), `result.json`, `all_figures.pdf`, and per figure a PDF,
PNG, SVG, renderer TSV, lineage and statistics TSV.

## Maintenance

- Version history: v1 (70/100), v2 (77.67), v3 (76.67), v4 (77.0), v5 (this
  release: report, data dictionary, outlier flags, collected figures, single
  command). Scores are the official results of earlier submissions.
- To change a rule, edit the relevant module, add a check to
  `scripts/test_pipeline.py`, and run the suite three times before release.
- Dependencies are pinned by the runtime image (NumPy, Matplotlib); no other
  packages are installed. If Matplotlib changes its text metrics, re-check
  `visual_qa` thresholds against the minimal example.
- Known limits: no paired or clustered tests, no XLS reader, at most eight
  verified discrete group encodings, CJK output requires an installed CJK font.

## Replay

From a generated output directory:

```bash
python -B code/pipeline.py --case replay_case.json --task task_snapshot.md --out .
```

Omit `--task` if no task snapshot was produced. The complete output directory can
be moved before running the same command.

## Minimal example

```bash
python3 -B scripts/pipeline.py \
  --case examples/min_example/input/case.json --out /tmp/figure-demo
```
