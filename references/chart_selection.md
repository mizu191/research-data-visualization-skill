# Chart selection rules

Routing is determined by analysis purpose and resolved column types in
`plotting.route_chart`, with reasons and rejected alternatives retained in each
figure record.

| x / request | y / purpose | chosen chart |
| --- | --- | --- |
| categorical | continuous comparison + explicit interval | mean bar + SD/SEM/CI95 + raw points |
| categorical | comparison with very small groups | points + mean, undefined dispersion omitted |
| categorical | comparison with large groups | Tukey boxplot + raw points |
| continuous | continuous relationship, no fit | scatter only |
| continuous | continuous relationship + `fit` | scatter + pooled OLS |
| continuous + group | relationship + `fit_group` | scatter + one OLS per group |
| multiple continuous variables | correlation heatmap hint | pairwise-complete Pearson matrix |
| ordered numeric/datetime | trend | raw points + repeated-x mean line |
| continuous | distribution | shared-edge Sturges histogram |
| whole + component | non-negative composition | stacked values or proportions |
| categorical | count/frequency | sorted count bars |

Pie charts and angle/area magnitude encodings are not implemented. Unordered
observations are not connected by lines. Bars use a zero baseline. A wide
comparison is converted to long form only with a shared unit or explicit
reviewed `allow_shared_scale=true`; incompatible units fail.

## Comparison sample size and intervals

Small groups retain their observations without inventing dispersion. For n=1,
SD/SEM/CI95 are undefined and no error bar is drawn. Explicit intervals use
sample SD, SEM=SD/√n, or t-based 95% CI. Large-n boxplots use linear quartiles,
Tukey 1.5×IQR whiskers, and retained outliers. Exact per-group values are in
`figure_N_statistics.tsv`.

## Fits are opt-in

`fit=true`, `fit_group=true`, `fit_by_group=true`, or `fit_line=true` activates
OLS. Without one of these fields, no line is introduced—even if a confidence
band was mentioned. Grouped fits have independent group statistics and captions.
A band requires residual df>0; undefined bands are recorded rather than drawn as
zero width.

## Heatmaps and distributions

Heatmap scale is fixed to [-1,1]. Constant/insufficient cells are grey `NA`, not
zero or an implied diagonal one. Full pair n/r/p values are always tabulated.
Cell annotations are omitted above 16 variables; short keys and wider automatic
canvas are used when needed without overriding explicit journal dimensions.

Histograms use common edges across groups and export every group's count in every
bin. Line charts export each repeated-x mean and its source n. Stacked charts
reject negative components and distinguish observed, true-zero, unobserved, and
zero-total-undefined states.
