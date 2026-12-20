---
name: research-data-visualization
description: Turn a research data table and a figure request into publication-ready scientific figures (comparison, correlation, trend, distribution, composition, count, correlation heatmap) with explicit cleaning, statistics, chart selection, colour-blind/grayscale-safe encoding, full axis/unit/error-bar/caption annotation, and journal-grade PDF/PNG/SVG export, plus reproducible evidence and a structured result.json. Use when a case provides a dataset (CSV/TSV/JSON inline/SQLite) plus a task that asks to clean, analyse, visualise, or export figures, and requires verifiable, publication-grade output. Do not use for experimental design, statistical-method novelty, image retouching, or interactive dashboards.
---

# Research Data Visualization

Goal: every visual element on a figure must trace back to the source data, and
another person must be able to re-run the delivered snapshot + scripts and get
the same files.  A figure that "looks fine" but has a wrong axis, an undefined
error bar, or an angle-encoded comparison is a failure.

## When to use

Use this skill when a case supplies a research data table and a figure task that
needs comparison, correlation, trend, distribution, composition, category counts,
or a correlation heatmap; or when a journal column width, DPI, font, or export
format is specified; or when missing / non-finite / duplicate / small-sample /
too-many-category cases must be handled without silently deleting data.

Not for: experimental design, statistical-method innovation, image retouching, or
interactive dashboards.  Significance markers are rendered only from results the
case provides (with method + correction), or from a documented pairwise test
(Welch t for two groups; ANOVA/Kruskal-Wallis for three or more) when the case
explicitly requests `significance: true`; the test, raw and Holm-adjusted
p-values and post-hoc method are always written into the analysis record, never
asserted silently.

## Inputs

1. Read the actual `/input/case.json` and `/input/task.md` and any material files.
   Never infer the task from a dataset name or label.
2. Data may be inline (`dataset.rows`), CSV, TSV, JSON, or a read-only SQLite
   database.  SQLite accepts either `table` or one read-only SELECT/WITH `query`;
   query text and result origin are preserved.  Relative paths resolve against
   the case directory first, then every ancestor `input/` directory, then `/input`
   (Harbor layout).  If nothing is found, report every path tried; never guess
   the data.  An explicit wide comparison may name continuous `variables`; it is
   converted to long form only when units are compatible, with lineage retained.
3. `figure_requests[]` may contain: `figure_id`, `purpose`, `chart_hint`/`chart_type`,
   `x`, `y`, `group`, `variables`, `x_label`, `y_label`, `x_unit`, `y_unit`/`unit`,
   `title`, `panel`, `error_bar` (`sd|se|ci95|none`), `fit_group`, `significance`,
   `unit_id`/`replicate_unit` (the experimental unit column whose technical repeats
   are averaged before SD/SEM/CI), `venue`, `width_mm`, `height_mm`, `dpi`,
   `format`/`formats`.
4. `data_dictionary` entries give `label`, `type` (`continuous`/`categorical`/
   `datetime`/`ordinal`), `unit`, and declared `missing_values`/`sentinels`.  A
   numeric sentinel such as `-999` is matched numerically (so `-999.0` is caught)
   and excluded, then reported; it is never guessed globally.  The short `label`
   is the axis display name; the raw column name stays in lineage and analysis.
   Datetime columns are parsed, sorted and tick-formatted as dates.

## Execution (preferred deterministic path)

Run the bundled pipeline, which does cleaning, routing, statistics, rendering,
export and QA in one reproducible step:

```bash
python3 -B /skills/weekly-skill/scripts/pipeline.py \
  --case /input/case.json --task /input/task.md --out /app/output
python3 -B /skills/weekly-skill/scripts/validate.py \
  --case /input/case.json --result /app/output/result.json
python3 -B /skills/weekly-skill/scripts/validate_figures.py \
  --result /app/output/result.json
```

The pipeline needs only `numpy` + `matplotlib` (stdlib for CSV/JSON/SQLite).
If a figure request has no `x`/`y`/`variables` but the task text names them, first
write a small working case under `/app/work` that keeps the original `case_id`,
data reference and `output_contract`, and only adds the structured request; record
that translation in evidence.  Examples of the mapping:

- "compare the three groups' expression, error bars = SEM" →
  `{"purpose":"comparison","x":"<group>","y":"<value>","error_bar":"se"}`.
  Reject pie (angle) and connecting lines (unordered categories).
- "relationship between petal length and width coloured by species, with fit and
  confidence band" → `{"purpose":"correlation","x":"<len>","y":"<width>","group":"<species>","fit_group":true}`.
- "explore the correlation structure of all variables" →
  `{"purpose":"correlation","chart_hint":"heatmap"}` (continuous columns auto-detected).

## Chart routing (also used for manual verification)

| Purpose / data | Chart | Rejected |
| --- | --- | --- |
| categorical x, continuous y, explicit error bar | bar + mean + error + raw points | pie (angle), line (unordered) |
| categorical x, continuous y, n<3 | raw points + mean marker | pie, line |
| categorical x, continuous y, all groups n≥10 | boxplot + jitter points | pie, line |
| explicit wide comparison columns, compatible units | wide-to-long, then the appropriate comparison | pie, heatmap without a correlation purpose |
| continuous x, continuous y | scatter (+ OLS + 95% CI band if df>0) | line connecting unordered points |
| many continuous variables | correlation heatmap, Pearson, scale fixed [-1,1] | scatter (can't show matrix) |
| ordered / temporal x (numeric or datetime) | line series sorted by x, date ticks | grouped bar |
| continuous distribution | histogram (Sturges) | pie |
| parts of a whole | stacked bars | pie |
| category frequencies | sorted horizontal bars | pie |

Encoding: position/length for the primary comparison; colour for group; shape as
a second channel for grouped scatter plots when group count ≤ 7.  Never use
angle/area to encode magnitude or connect means of unordered categories.  Bars
start at 0; tick limits cover raw points, error bars and significance brackets.

## Annotation and captions

- Axis labels are `label (unit)` from the data dictionary; if no unit, label only;
  if no label, the dictionary label, then the raw column name (never `None`).
- Error bars are always one of SD / SEM / 95% CI and named in the caption.
- Captions are self-contained: what is plotted, n, statistical method, error-bar
  definition, and the significance test/method when markers are drawn.
- Panel letters `(a) (b) …` precede titles.
- Technical replicates: when `unit_id`/`replicate_unit` is given, repeats within a
  unit are averaged first, so SD/SEM/CI treat one unit as one observation; the
  aggregation count is recorded, not silently dropped.

## Readability and export

- Okabe-Ito colour-blind-safe palette, ordered by grayscale luminance so grayscale
  prints preserve category order; heatmap uses a diverging map fixed to [-1, 1].
- Base font size scales with `min(width, 1.55·height)`; never below 6 pt after a
  single-column shrink.  Many categories → horizontal layout + taller canvas,
  label rotation, or size reduction, with each adjustment recorded.
- Every figure exports PDF (embedded TrueType fonts) + PNG (≥ 300 dpi, default
  600) + editable SVG.  Unsupported requested formats are reported as
  `format_gaps` and force `partial`, never silently dropped or faked.  Validators
  check actual files, PNG dpi, PDF font embedding, SVG text and SHA-256.

## Error handling (never fabricate, never silently drop)

- Missing / NaN / Inf / declared sentinel or missing marker → exclude that
  observation for that figure, record the source row and reason (numeric sentinels
  are matched numerically, e.g. `-999` catches `-999.0`).
- Duplicates → keep and report by default; remove only if explicitly requested.
- n=1 → SD/SEM/CI are `null` (not 0); draw the point; pairwise tests against an
  n=1 or zero-variance group are skipped and reported, not fabricated.
- Constant variable / zero-variance x → correlation/fit are `null`; an entirely
  undefined heatmap is an error rather than a matrix of fabricated ones/zeros.
- n≤2 regression → no 95% confidence band (df=0); a line may remain, with the
  limitation stated in the caption.
- Too many categories → adapt layout; do not truncate the data.
- CJK labels → select a real regular CJK font when present; if none exists,
  record the limitation and mark affected output partial instead of accepting tofu.
- Single figure fails → other figures continue; that figure gets `status=error`
  with the real reason.  Any failure ⇒ overall status is `partial`, never `complete`.
  Dataset/case failures and unexpected exceptions still write `result.json` with
  `case_id`, contract fields, sources, uncertainty and change records.

## Output contract

`/app/output/result.json` keeps `case_id` and every field of the case's
`output_contract` (fields the pipeline cannot produce are explicitly null and
marked `unmet`, and force `partial`).  Declared field types are honored: when
`status` is declared as a string, its value is `complete`/`partial`/`error` and
the structured object remains available as `status_detail`.  The result also has:

- `status` (overall + per-figure), `summary`
- `figures[]`: routing decision + rejected alternatives, chart type, caption,
  analysis/stats, `chart_elements` (explicit axis/unit/legend/error-bar/
  significance/colorbar/caption/export completeness), layout adjustments, format
  gaps, file hashes, QA
- `data_to_visual_map`: source column → visual channel per figure
- `figure_N.tsv` + `figure_N_lineage.json`: the exact renderer input (including
  wide-to-long or unit-level aggregation) and every source row behind each row
- `baseline_comparison`: deterministic defence table vs common base-agent failures
- `evidence_map`: source snapshot, cleaned TSV, data_quality, hashes, versions,
  an executable code snapshot under `code/`, and a repro command using that snapshot
- `qa.numerical`: independent stdlib recomputation of comparison means/SD and
  correlation/OLS values, with observed differences and match flags
- `uncertainty`, `change_records`, `sources`, and literal aliases `statistics`,
  `evidence`, `results`, `anomalies` so common contract field names resolve

Reproducibility is byte-level for the plotted artifacts: re-running in the same
environment regenerates identical PDF/PNG/SVG and TSV files (metadata timestamps
are normalised).  Run timestamps (`generated_at`, `run_plan.started_at`,
`change_records.at`), absolute output paths and environment/font metadata may
change and are not claimed to be byte-invariant.

## Self-check

```bash
cd /app/output
bash data_prep.sh 2>/dev/null || true   # if present
python3 -B /skills/weekly-skill/scripts/validate.py --case /input/case.json --result /app/output/result.json
python3 -B /skills/weekly-skill/scripts/validate_figures.py --result /app/output/result.json
# Regression suite (missing/sentinel/duplicate lineage/n=1/n=2/constant/
# datetime/SQLite query/contract types/wide tables/technical replicates/
# Holm-corrected significance/export gaps/independent QA/reproducibility):
python3 -B /skills/weekly-skill/scripts/test_pipeline.py
```

After the automatic checks, view the actual PNGs (or re-render the PDF) and check
for label overlap, garbled text, occlusion and scientific meaning.  Automated
file checks are not a substitute for a visual review.
