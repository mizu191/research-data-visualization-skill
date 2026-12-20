# Statistical methods (documented, deterministic)

The pipeline reports statistics with the exact method, so a reader can re-derive
every number.  All tests are two-sided unless stated otherwise.

## Descriptive statistics (per group, per figure)

- `n` — number of finite observations after cleaning (and, for figures with
  `unit_id`/`replicate_unit`, after averaging technical repeats within a unit).
- `mean` — arithmetic mean.
- `sd` — sample standard deviation, denominator `n-1` (numpy `ddof=1`).
- `se` — standard error of the mean, `sd / sqrt(n)`.
- `ci95` — 95% confidence interval of the mean, `t_{0.975, n-1} * se`;
  the t quantile is obtained by numerical inversion of the t CDF for every df
  (including df>30), not by an undocumented normal approximation.
- For `n = 1`, `sd`/`se`/`ci95` are `null`, not `0`.

## Correlation

- Pearson `r` on complete pairs taken from the **same original rows**; x and y
  missing values are never filtered independently.  Report `n` and, where defined,
  the two-sided p-value.
- Two-sided p-value via the t transform
  `t = r * sqrt((n-2)/(1-r^2))`, `df = n-2`, using the regularized incomplete
  beta function.  Requires `n >= 3`; a constant variable gives `r = null`.
- The correlation heatmap fixes the colour scale to `[-1, 1]`; pairs with fewer
  than 3 complete observations or a constant variable are left blank (not 0).
  A constant variable's diagonal cell is also blank because its self-correlation
  is undefined.

## Regression

- Ordinary least squares `y ~ x` (numpy `polyfit`, degree 1): slope, intercept,
  `R^2`, and a 95% mean-confidence band `mean ± t_{0.975,n-2} * SE_mean`.
- Zero-variance `x` → slope/intercept/`R^2` are `null`.
- For `n <= 2`, a fitted line may be shown but the 95% confidence band is
  undefined (zero residual degrees of freedom); no zero-width band is fabricated.

## Group comparison and significance (only when requested)

- `significance: true` / `"auto"` triggers a documented test across the x-axis
  categories (values pooled over a group channel when present).
- Two groups → **Welch two-sample t-test** (unequal variance): test statistic,
  Welch-Satterthwaite `df`, two-sided p.  A zero-variance or n=1 group is skipped
  and reported, not tested against falsely.
- Three or more groups, all approximately normal (a permissive skewness/kurtosis
  screening: `|skew| < 2` and `|excess kurtosis| < 7`) → **one-way ANOVA**
  (F statistic, `df1 = k-1`, `df2 = N-k`, p via the F distribution).
- Otherwise → **Kruskal-Wallis H** (midranks, standard tie correction, chi-square p).
- Post-hoc tests match the omnibus family: Welch t-tests after ANOVA; two-sided
  Mann-Whitney U tests (normal approximation with tie and continuity correction)
  after Kruskal-Wallis.  Three or more groups use **Holm-adjusted pairwise
  p-values** for `ns`, `*`, `**`, `***`; the raw and adjusted p-values, test
  statistics, correction and untestable-pair reasons are recorded.  The chart
  caption names the method.

## Provided significance (passthrough)

A `significance` object already supplied by the case (`{method, pairs:[{a,b,label}]}`,
or an equivalent list) is rendered verbatim with its stated method; no test is
invented and nothing is re-labelled.

## Numerical implementation

- Regularized incomplete beta `I_x(a,b)` (continued fraction) for t, F and
  correlation p-values.
- Regularized incomplete gamma (series + Lentz continued fraction) for
  chi-square (Kruskal-Wallis) p-values.
- No `pandas`/`scipy` dependency: `numpy` + `matplotlib` + stdlib only.
