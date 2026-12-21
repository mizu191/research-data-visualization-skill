# Minimal example (synthetic, 24 rows)

This example only exercises the pipeline interface; its 24 rows are synthetic
and are **not** a formal case result.  It contains one comparison, one grouped
correlation, and one correlation heatmap.

```bash
cd <skill-root>
python3 -B scripts/pipeline.py \
  --case examples/min_example/input/case.json \
  --out /tmp/figure-demo
python3 -B scripts/validate.py \
  --case examples/min_example/input/case.json \
  --result /tmp/figure-demo/result.json
python3 -B scripts/validate_figures.py --result /tmp/figure-demo/result.json
```

Expected: three figures `F1` (bar + SEM + raw points), `F2` (scatter + per-group
fit + 95% band), and `F3` (4×4 correlation heatmap), each exported as fixed-size
PDF/PNG/SVG, with `result.json` reporting `status.overall = "complete"`. The
output includes per-figure statistics TSVs, `captions.md`, a complete artifact
manifest, and relocatable replay inputs. Figure bytes are identical on re-runs.
