# Chart selection rules

A chart is chosen by (analysis purpose, data types), not by habit.  This is the
decision table implemented in `scripts/plotting.py:route_chart`.

## Decision table

| x type | y type | purpose | chosen | rejected and why |
| --- | --- | --- | --- | --- |
| categorical | continuous | comparison + error_bar | `bar_with_error_points` | pie: angle encodes magnitude poorly; line: unordered categories must not be connected |
| categorical | continuous | comparison (any n<3) | `point_comparison` | pie; line |
| categorical | continuous | comparison (any n≥10) | `boxplot_points` | pie; line |
| continuous | continuous | correlation | `scatter_with_fit` | line: unordered observations must not be connected; bar: x is not categorical |
| (many continuous) | — | correlation / heatmap hint | `correlation_heatmap` | scatter: cannot show a matrix |
| ordered / datetime | continuous | trend / time | `line_series` | bar: time series as grouped bars obscures the trend |
| continuous | — | distribution | `histogram` (Sturges) | pie: distribution is not composition |
| categorical | numeric measure | composition | `stacked_bar` | pie: area/angle compare poorly |
| categorical | — | count / frequency | `category_count` (sorted horizontal) | pie |

## Why not pie charts

Human perception compares length/position far more accurately than angle or
area (Cleveland & McGill).  Pie charts are rejected for every comparison,
distribution, composition and count route in this skill, unless a case
explicitly and only requests one (which is then honoured and recorded).

## Sample-size routing for comparisons

- group n < 3: raw points + mean marker only; no summary error (SD undefined).
- 3 ≤ n < 10: raw points + mean; error bar only when explicitly requested.
- n ≥ 10: boxplot (median, IQR, 1.5·IQR whiskers) + jittered raw points.

`error_bar` must be one of `sd` (sample SD, ddof=1), `se` (SEM = sd/√n),
`ci95` (95% CI of the mean, t-based).  Undefined values are `null`, never 0.

## Fit and confidence band

- `scatter_with_fit` fits OLS; a 95% mean-confidence band is drawn (t-based).
- `fit_group=true` fits separately per group; otherwise one overall fit.
- Zero-variance x or <2 complete pairs → no fit (recorded as `null`), but the
  points are still drawn.

## Correlation heatmap

- Pairwise-complete Pearson r.
- Colour scale fixed to [-1, 1] with a colourbar (a fixed scale keeps magnitude
  honest across plots).
- Constant variables or pairs with <3 complete observations are blank (`null`),
  never 0.
