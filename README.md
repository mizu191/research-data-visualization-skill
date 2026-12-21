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
  statistics TSVs, captions, code snapshots, and a complete artifact manifest;
- relocatable replay from delivered inputs, including preserved SQLite query
  provenance and validation that cannot fall back to the original output path;
- a structured `result.json` preserving every declared output-contract field and
  honestly rejecting unresolved columns, unmet requests, or incomplete QA.

## Layout

- `SKILL.md` — Skill entry point, workflow, and decision rules.
- `scripts/pipeline.py` — deterministic end-to-end pipeline.
- `scripts/analysis_plan.py`, `dataio.py`, `plotting.py`, `vizkit.py` — planning,
  input/lineage, rendering, and statistical implementations.
- `scripts/visual_qa.py` — measured layout, glyph, colour, and artist audit.
- `scripts/validate.py`, `validate_figures.py` — strict result and publication-file checks.
- `scripts/test_pipeline.py` — 111 regression checks, including same-output and
  relocated replay.
- `references/` — output contract, chart selection, encoding, export, and statistics.
- `examples/min_example/` — a synthetic 24-row example, not a formal case result.
- `SUBMISSION.md` — task and implementation statement.

## Run

```bash
python3 -B scripts/pipeline.py \
  --case /input/case.json --task /input/task.md --out /app/output
python3 -B scripts/validate.py --case /input/case.json --result /app/output/result.json
python3 -B scripts/validate_figures.py --result /app/output/result.json
python3 -B scripts/test_pipeline.py
```

Requires only NumPy, Matplotlib, and the Python standard library.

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
