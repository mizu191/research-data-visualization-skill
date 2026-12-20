# research-data-visualization

A publication-grade scientific data visualization skill for the Agentic Science
Playground challenge **科研数据可视化** (`challenge-9562cc8d`).

## What it does

Turns a research data table (CSV / TSV / JSON inline / SQLite) and a figure
request into publication-ready figures — comparison, correlation, trend,
distribution, composition, category counts, and correlation heatmaps — with:

- explicit data cleaning (missing / non-finite / declared sentinels and missing
  markers / duplicates are recorded, never silently dropped; numeric sentinels
  such as `-999` also match `-999.0`);
- purpose × data-type chart routing with rejected alternatives;
- documented statistics: descriptive stats with exact t quantiles, pairwise-complete
  Pearson r with p, OLS with a 95% CI band when df>0, and — only when requested —
  Welch / ANOVA / tie-corrected Kruskal-Wallis with Welch or Mann-Whitney post-hoc
  tests and Holm-adjusted significance labels;
- colour-blind-safe (Okabe-Ito) and grayscale-ordered encoding;
- full axis/unit/error-bar/caption annotation, plus an explicit per-figure
  `chart_elements` completeness record;
- design-aware technical-replicate aggregation, explicit wide-to-long comparison,
  datetime axes, and SQLite SELECT/WITH queries;
- journal-grade export: embedded-font PDF + ≥300 dpi PNG + editable SVG, checked
  against actual file bytes;
- reproducible evidence: source snapshot, exact renderer-input TSV and original-row
  lineage, code snapshot, hashes, versions, and independent numerical rechecks;
- a structured `result.json` that keeps `case_id` and every `output_contract`
  field, honors declared types, and reports unmet fields/failures honestly.

## Layout

- `SKILL.md` — the skill entry point (frontmatter + workflow + rules).
- `scripts/pipeline.py` — deterministic end-to-end pipeline.
- `scripts/vizkit.py`, `scripts/dataio.py`, `scripts/plotting.py` — helpers.
- `scripts/validate.py`, `scripts/validate_figures.py` — self-checks.
- `scripts/test_pipeline.py` — regression suite (73 numerical, contract, edge-case
  and byte-reproducibility checks).
- `references/` — output contract, chart selection, encoding, export,
  statistical methods.
- `examples/min_example/` — a synthetic 24-row example (not a formal case result).
- `SUBMISSION.md` — task/work/effect statement.

## Run

```bash
python3 -B scripts/pipeline.py \
  --case /input/case.json --task /input/task.md --out /app/output
python3 -B scripts/validate.py --case /input/case.json --result /app/output/result.json
python3 -B scripts/validate_figures.py --result /app/output/result.json
python3 -B scripts/test_pipeline.py   # optional regression suite
```

Requires only `numpy` + `matplotlib` + the Python standard library.

## Minimal example

```bash
python3 -B scripts/pipeline.py \
  --case examples/min_example/input/case.json --out /tmp/figure-demo
```
