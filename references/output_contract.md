# result.json output contract

`pipeline.py` writes `/app/output/result.json`.  This document specifies the
shape so the harness and the verifier agree on what "complete" means.

## Root fields

| field | type | meaning |
| --- | --- | --- |
| `case_id` | string | copied from `case.json`; never invented |
| `title` | string | case title |
| `status` | object or contract-declared string | `{overall, figures_complete, figures_total, unmet[], notes[]}`; when a string is declared, details move to `status_detail` |
| `summary` | string | one-paragraph honest summary of figures + cleaning |
| `figures` | list | one record per figure request |
| `data_to_visual_map` | list | source column → visual channel per figure |
| `baseline_comparison` | list | deterministic defence table vs base-agent failures |
| `data_quality` | object | cleaning record (missing/duplicate/sentinel handling) |
| `evidence_map` | object | snapshots, hashes, versions, repro command |
| `uncertainty` | list | limitations and failures |
| `change_records` | list | audit trail |
| `sources` | object | input paths and dataset origin |
| `output_contract` | object | declared contract + per-field binding |
| `generated_at` | string | ISO-8601 UTC; run timestamps and absolute paths may vary |

## status

- `complete`: every requested figure rendered and passed QA.
- `partial`: at least one figure failed, or a dependency/format gap remains.
- `error`: the case could not be processed at all.

A figure is `complete` only when its PDF + PNG + SVG all exist and pass the
file checks.  Any failure downgrades the whole result to `partial`.

## figure record

| field | meaning |
| --- | --- |
| `figure_id` | stable id from the request |
| `status` | complete / error |
| `chart_type` | resolved concrete type |
| `routing` | `{chart_type, reason, rejected[], purpose, error_bar}` |
| `title`, `panel` | annotation |
| `caption` | self-contained caption (n, method, error-bar meaning) |
| `analysis` | `{stats, caption, chart_family, layout_adjustment}` |
| `layout_adjustment` | list of layout adaptations and why |
| `format_gaps` | requested-but-unsupported formats |
| `files` | `{pdf:{path,bytes,sha256}, png:{...}, svg:{...}}` |
| `data_files` | figure TSV + spec + analysis + lineage JSON |
| `qa` | `{files, numerical, repro}` |

## output_contract binding

`case.json` may declare an `output_contract`.  `result.json.output_contract`
reports, for each declared field, whether the pipeline produced it
(`produced`), mapped it (`produced_or_mapped`), or did not produce it
(`unmet`).  Unmet fields also appear in `status.unmet`.  The pipeline never
fabricates a value for an unmet field.

## Reproducibility guarantee

With the same `case.json` and dataset, two pipeline runs produce byte-identical
`figure_N.pdf`, `figure_N.png`, `figure_N.svg`, `cleaned_data.tsv` and
`data_quality.json`.  PDF `CreationDate/ModDate`, SVG `<dc:date>` and per-run
random ids are normalised to fixed values.  Only `generated_at` changes.
