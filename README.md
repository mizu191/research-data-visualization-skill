# research-data-visualization

A publication-grade scientific data visualization skill for the Agentic Science
Playground challenge **科研数据可视化** (`challenge-9562cc8d`).

## What it does

Turns a research data table (CSV / TSV / JSON inline / SQLite) and a figure
request into publication-ready figures — comparison, correlation, trend,
distribution, composition, category counts, and correlation heatmaps — with:

- explicit data cleaning (missing / non-finite / declared sentinels / duplicates
  are recorded, never silently dropped);
- purpose × data-type chart routing with rejected alternatives;
- colour-blind-safe (Okabe-Ito) and grayscale-ordered encoding;
- full axis/unit/error-bar/caption annotation;
- journal-grade export: embedded-font PDF + ≥300 dpi PNG + editable SVG;
- reproducible evidence: source snapshot, cleaned TSV, hashes, versions, and a
  byte-deterministic re-run guarantee;
- a structured `result.json` that keeps `case_id` and the case's
  `output_contract`.

## Layout

- `SKILL.md` — the skill entry point (frontmatter + workflow + rules).
- `scripts/pipeline.py` — deterministic end-to-end pipeline.
- `scripts/vizkit.py`, `scripts/dataio.py`, `scripts/plotting.py` — helpers.
- `scripts/validate.py`, `scripts/validate_figures.py` — self-checks.
- `references/` — output contract, chart selection, encoding, export specs.
- `examples/min_example/` — a synthetic 24-row example (not a formal case result).
- `SUBMISSION.md` — task/work/effect statement.

## Run

```bash
python3 -B scripts/pipeline.py \
  --case /input/case.json --task /input/task.md --out /app/output
python3 -B scripts/validate.py --case /input/case.json --result /app/output/result.json
python3 -B scripts/validate_figures.py --result /app/output/result.json
```

Requires only `numpy` + `matplotlib` + the Python standard library.

## Minimal example

```bash
python3 -B scripts/pipeline.py \
  --case examples/min_example/input/case.json --out /tmp/figure-demo
```
