# Minimal example (synthetic, 24 rows)

This example only exercises the pipeline interface; its 24 rows are synthetic
and are **not** a formal case result.  It contains one comparison, one grouped
correlation, and one correlation heatmap.

```bash
cd <skill-root>
python3 -B scripts/run_case.py \
  --case examples/min_example/input/case.json \
  --out /tmp/figure-demo
```

The command prints a JSON summary and runs both validators. To run the steps
separately, call `scripts/pipeline.py`, then `scripts/validate.py --case … --result …`
and `scripts/validate_figures.py --result …`.

Expected: three figures `F1` (bar + SEM + raw points), `F2` (scatter + per-group
fit + 95% band), and `F3` (4×4 correlation heatmap), each exported as fixed-size
PDF/PNG/SVG, with `result.json` reporting `status.overall = "complete"`. The
output includes per-figure statistics TSVs, `captions.md`, `report.md`,
`data_dictionary.md`, `all_figures.pdf`, a complete artifact
manifest, and relocatable replay inputs. Figure bytes are identical on re-runs.
