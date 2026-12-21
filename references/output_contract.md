# result.json output contract

`pipeline.py` writes `result.json` in the requested output directory. It keeps
`case_id` and every field declared by the input `output_contract`; unmet fields
are present as null and force an honest non-complete status.

## Root records

| field | meaning |
| --- | --- |
| `case_id`, `title` | copied input identity |
| `status` | `{overall, figures_complete, figures_total, unmet[], notes[]}`; if the contract declares a string, the overall string is used and the object is retained as `status_detail` |
| `summary` | rendered counts and cleaning scope |
| `figures` / `results` | one record per requested figure |
| `data_quality`, `analysis_plan` | cleaning/provenance and resolved field decisions |
| `data_to_visual_map` | source columns to visual channels |
| `evidence_map` / `evidence` | input/source/code hashes, versions, manifest, captions, replay command |
| `sources` | resolved path, inline origin, SQLite table/query, attempted paths |
| `uncertainty`, `change_records`, `anomalies` | limitations and audit trail |
| `captions` | path and SHA-256 for `captions.md` |
| `output_contract` | declared fields, produced/mapped/unmet binding, unmet reasons |

`statistics` aliases the per-figure statistics mapping. A root with no figures,
or one containing only error figures, is not a valid complete delivery.

## Status rules

- `complete`: every figure passed numerical, visual/glyph/layout, file, hash, and
  physical-dimension checks; all requested formats and contract fields are met.
- `partial`: a figure failed or remains limited, an inference request was
  declined, a format is unsupported, or an output-contract field is unmet.
- `error`: the case could not be processed.

`qa.numerical.all_match` must be true with a non-empty check set; null is not a
pass. `qa.visual.ok` must also be true. Warnings that affect a requested feature
prevent `complete`.

## Figure record

Each record contains `figure_id`, `status`, concrete `chart_type`, routing and
rejected alternatives, title/panel, caption, `analysis`, `chart_elements`,
layout adjustments, warnings/format gaps, `files`, `data_files`, and `qa`.

- `files`: PDF/PNG/SVG path, bytes, SHA-256, requested width/height, DPI and
  expected PNG pixels where applicable.
- `data_files`: renderer TSV, specification, analysis, source-row lineage, and
  `statistics_tsv`.
- `qa.numerical`: independent stdlib reconstruction of the chart family's visual
  primitives, including group intervals, boxplot statistics, grouped fits and
  bands, heatmap cells, histogram counts, repeated-x means, stacks, and counts.
- `qa.visual`: text boxes, clipping/overlap, font sizes, actual font-file glyph
  coverage, artist geometry hashes, and heuristic colour/CVD audit.
- `qa.files`: PNG CRC/non-blank/DPI/pixels/physical size, PDF embedded font and
  MediaBox, SVG editable expected text, relocation-safe path resolution, and
  hash verification.

## Replay and manifest

`replay_case.json`, `source_data.tsv`, optional `task_snapshot.md`, and `code/`
form a self-contained input. `evidence_map.run_plan.command` is relative to the
output directory and works both in place and after relocation.

`artifact_manifest.json` records every delivered file except itself, using
relative path, byte count, and SHA-256; it includes the final `result.json`.
Figure PDF/PNG/SVG bytes are deterministic across repeated runs. Timestamps,
absolute source paths, and consequently result metadata can change.
