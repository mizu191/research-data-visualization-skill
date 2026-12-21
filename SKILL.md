---
name: research-data-visualization
description: Turn a research data table and figure request into publication-ready, independently verified scientific figures for comparison, correlation, trend, distribution, composition, category counts, and correlation heatmaps. Use for CSV/TSV/JSON/inline/SQLite cases requiring data cleaning, explicit statistics, chart routing, axis/unit/error-bar/caption annotation, fixed-size PDF/PNG/SVG export, relocatable replay, and structured result.json. Do not use for experimental design, new statistical-method development, manuscript writing, image retouching, or interactive dashboards.
---

# Research Data Visualization

Every plotted primitive must trace to delivered source rows and executable code.
A visually attractive figure with an incorrect estimand, undefined interval shown
as zero, clipped label, or unverifiable statistic is not complete.

## Inputs and scope

1. Read the actual `case.json`, `task.md`, dictionary, and referenced material.
   Never infer a request from a dataset name. In the challenge runtime these are
   `/input/case.json` and `/input/task.md`; write intermediate work under
   `/app/work` and deliverables under `/app/output`.
2. Accept inline rows, CSV, TSV, JSON, and read-only SQLite tables or queries.
   Resolve relative paths against the case directory, ancestor `input/`
   directories, then `/input`; report all attempted paths on failure.
3. `figure_requests[]` supports `figure_id`, `purpose`, `chart_hint`, `x`, `y`,
   `group`, `variables`, labels/units, `title`, `panel`, `error_bar`
   (`sd|se|ci95|none`), `fit`, `fit_group`/`fit_by_group`, `confidence_band`,
   `significance`, `inference_design`, `unit_id`/`replicate_unit`, `venue`,
   `width_mm`, `height_mm`, `dpi`, and `formats`.
4. Dictionary labels and units drive display text; raw column names remain in
   lineage. Declared missing markers and numeric sentinels are excluded and
   recorded. Datetime values are parsed with offsets respected; naive values use
   UTC.
5. `analysis_plan.py` resolves fields by exact column/dictionary matches, task
   mentions, or a unique compatible schema. It does not substitute the first
   column for an ambiguous axis. Duplicate identifiers and unresolved requests
   are explicit issues.

## Deterministic execution

Resolve scripts from the loaded Skill directory. Run the single entry point
first, before any exploration, so complete deliverables are saved early within
the execution budget:

```bash
python3 -B /skills/weekly-skill/scripts/run_case.py \
  --case /input/case.json --task /input/task.md --out /app/output
```

It renders every requested figure, runs both strict validators, and prints one
JSON summary (per-figure status, caption, warnings, validator results and output
paths). Exit code 0 means both validators passed. A non-zero code does not mean
outputs are missing: `result.json`, figures and `report.md` are still written,
and the summary names the exact limitation to report. The two steps can also be
run separately:

```bash
python3 -B /skills/weekly-skill/scripts/pipeline.py \
  --case /input/case.json --task /input/task.md --out /app/output
python3 -B /skills/weekly-skill/scripts/validate.py \
  --case /input/case.json --result /app/output/result.json
python3 -B /skills/weekly-skill/scripts/validate_figures.py \
  --result /app/output/result.json
```

Only Python stdlib, NumPy, and Matplotlib are required; a typical case finishes
in well under a minute. Do not run `test_pipeline.py` while solving a case: it
is the maintainers' regression suite and takes about a minute.

## Routing and statistical semantics

| Purpose and data | Delivered chart |
| --- | --- |
| categorical x, continuous y, explicit error bar | mean bars, declared interval, raw points |
| categorical comparison with very small n | points and mean without fabricated dispersion |
| categorical comparison with large n | Tukey boxplot and raw points |
| continuous x/y, no fit requested | scatter observations only |
| continuous x/y with `fit=true` | overall OLS layer over raw observations |
| continuous x/y with `fit_group=true` | separate OLS layer and statistics for every rendered group |
| ordered numeric or datetime x | sorted line; repeated-x mean trend plus raw points |
| continuous distribution | shared-edge Sturges histogram |
| parts of a whole | non-negative stacked bars; within-category proportions when requested |
| category frequencies | sorted count bars |
| multiple continuous variables, heatmap requested | pairwise-complete Pearson matrix on fixed [-1,1] scale |

Reject angle/area encodings for magnitude and lines connecting unordered
categories. Bars start at zero. Wide-to-long comparison requires compatible
units or an explicit reviewed shared-scale declaration.

Raw scatter is the default: `confidence_band` alone does not request a model.
For OLS, report slope, intercept, and R²; zero response variance makes R²
undefined. The 95% mean-confidence band requires residual df > 0, so a two-point
fit has an undefined band rather than a zero-width band. Grouped-fit captions
must report each group's own n/r/slope/intercept/R², never pooled values under a
group label.

For comparisons, n=1 has `sd=se=ci95=null`; omit the undefined interval while
retaining the point and mean. Boxplots use linear-interpolated quartiles and
Tukey 1.5×IQR whiskers, retaining outliers. See
`references/statistical_methods.md` for inference rules.

## Encoding and measured readability

- Position/length carries the primary comparison. Colour is not the sole group
  channel: scatter/line figures add marker/line styles, histograms add hatches,
  and dodged/stacked figures retain geometric position.
- The discrete palette and redundant channels are verified for at most eight
  groups. More than eight groups are not silently truncated or claimed to be
  faceted: retain the output but mark it `partial` with the encoding limitation.
- Heatmap NA cells are opaque grey with `NA`, visually distinct from r=0.
  Undefined diagonal cells follow the same rule. Cell text colour is selected by
  measured contrast. Large matrices use a wider canvas or short keys and move
  exact values to the companion table; annotations are omitted above 16 variables.
- `visual_qa.py` measures actual text bounding boxes, clipping, overlap, minimum
  6 pt fonts, font-file glyph coverage, artist geometry, fixed canvas dimensions,
  and heuristic grayscale/CVD colour distances. Left, centre, and right titles
  participate in wrapping. It changes margins/wrapping/rotation, not requested
  physical dimensions.
- Every figure exports fixed-canvas PDF with embedded TrueType fonts, PNG at
  ≥300 dpi (default 600), and SVG with editable text. Do not use tight bounding
  boxes that change journal width. Unsupported requested formats remain explicit
  `format_gaps`.

## Missing, duplicates, and failure states

- Missing/non-finite/sentinel values are excluded per visual primitive and
  recorded with source-row reasons; they are not zero-imputed.
- Duplicates are kept and reported unless removal is explicitly requested.
  Technical repeats are averaged within their observational unit before
  dispersion statistics, with original-row lineage retained.
- Null group membership is a visible `(missing)` category and remains distinct
  from a literal `"Missing"` value.
- Negative stacked components are invalid. A zero-total proportion category is
  `NA`, not a zero-height bar; unobserved and true-zero cells have separate states.
- A failed figure receives `status=error` while other figures continue. Missing
  glyphs, unresolved layout, failed numerical checks, missing exports, unmet
  significance, and incomplete contracts prevent `complete`.

## Deliverables and replay

`result.json` preserves `case_id` and every original `output_contract` field.
Unproduced fields are null with an explicit unmet reason. Each figure includes
routing/rejected alternatives, caption, chart elements, statistics, layer
semantics, file hashes, measured visual QA, independent numerical QA, and:

- `figure_N.tsv`: exact renderer rows;
- `figure_N_lineage.json`: source-row mapping;
- `figure_N_spec.json` and `figure_N_analysis.json`;
- `figure_N_statistics.tsv`: plotted group/pair/bin/fit/cell statistics;
- PDF, PNG, and SVG with hashes and physical-dimension checks.

The output also contains `analysis_plan.json`, `data_quality.json` (including
per-column outlier flags from Tukey 1.5×IQR fences and robust z-scores, reported
with source rows and never removed unless requested), source and cleaned TSVs,
`captions.md`, `data_dictionary.md`, `report.md` (a readable report that embeds
every figure with its caption, statistics, test results and limitations),
`all_figures.pdf` (one vector page per figure) with an `all_figures.png`
overview, a complete hashed `artifact_manifest.json`, code snapshots,
`replay_case.json`, `source_data.tsv`, and optional `task_snapshot.md`.
Run the recorded relocatable command from the output directory:

```bash
python -B code/pipeline.py --case replay_case.json --task task_snapshot.md --out .
```

Omit `--task` when no task snapshot exists. The same command must work in place
and after copying the complete output directory. Figure PDF/PNG/SVG bytes are
deterministic; timestamps and machine-specific source paths in result metadata
may differ.

## After the run

1. Read the printed summary and `report.md`. Open `all_figures.png` (or the
   individual PNGs) and confirm that the figures answer the task and show no
   occlusion that the automated checks cannot judge.
2. If a request is unresolved, a figure is partial, or a test was declined, do
   not repair the figure by hand. Fix the request only when the task text
   clearly supplies the missing field, re-run the same command, and keep the
   earlier limitation in the record.
3. State the result in the final answer: `case_id`, overall status, each
   figure's id, chart type and caption, the key statistics and test results from
   the report, outlier and missing-data counts, every remaining limitation from
   `uncertainty`, and the paths of `report.md`, `all_figures.pdf` and
   `result.json`. Never describe a partial figure as complete.

## Verification (maintainers only)

```bash
python3 -B /skills/weekly-skill/scripts/test_pipeline.py
```

The suite covers numerical kernels, missing/sentinel/duplicate data, small n,
constant variables, explicit fit layers, NA heatmaps, histogram counts,
composition states, datetime, technical replicates, inference design, long panel
titles, group-channel limits, outlier flags, the report and collected figure
document, the single-command runner, strict validators, deterministic exports,
and same-output/relocated replay. `references/reuse_guide.md` lists the reusable
theme, palette, statistics and QA functions together with a review checklist.
