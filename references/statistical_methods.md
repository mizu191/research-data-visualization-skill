# Statistical methods

All tests are two-sided unless stated otherwise. Every reported statistic is
also written to a machine-readable table and checked by an independent path.

## Descriptive statistics

For each rendered category/group after declared cleaning and any observational
unit aggregation:

- n is the finite observation count;
- mean is the arithmetic mean;
- SD is the sample standard deviation with denominator n−1;
- SEM is SD/√n;
- CI95 half-width is `t(0.975, n−1) × SEM`.

For n=1, SD/SEM/CI95 are null and no interval artist is drawn. Boxplots use
linear percentile interpolation for Q1/median/Q3 and Tukey 1.5×IQR fences;
whiskers are the most extreme observations inside the fences and outliers remain
visible.

## Correlation

Pearson r uses pairwise-complete finite observations and reports its own n. The
p-value uses `t = r√((n−2)/(1−r²))`, df=n−2. It requires n≥3 and non-zero
variance in both variables. Undefined values are null.

Heatmaps have a fixed [-1,1] colour scale. Constant or insufficient pairs,
including undefined diagonal cells, are opaque grey `NA`, not zero. The companion
statistics table contains every unique pair's n/r/p and undefined reason, plus
variable-key/full-label mappings.

## Regression and fit layers

Scatter defaults to observations only. `fit=true` requests one pooled OLS model;
`fit_group=true` or `fit_by_group=true` requests a separate model for every
rendered group. A confidence-band option without a fit does not introduce a fit.

OLS reports slope, intercept, and R². Zero-variance x makes the fit undefined;
zero-variance y can have a defined slope but undefined R². The 95% confidence
band concerns the fitted mean:

`fitted mean ± t(0.975,n−2) × SE(fitted mean)`.

It requires residual df>0. A two-point line therefore has no band, rather than a
zero-width interval. Group captions use only that group's statistics.

## Requested group significance

A supplied significance object/list is passed through with its stated method and
is not recomputed. `significance=true` or `"auto"` uses:

- two groups: Welch unequal-variance t-test;
- at least three groups and no group flagged by the documented permissive
  skewness/excess-kurtosis screen: one-way ANOVA, followed by pairwise Welch
  tests with Holm adjustment;
- otherwise: tie-corrected Kruskal–Wallis, followed by Dunn pooled-rank tests
  with Holm adjustment across the complete pair family.

Stars use adjusted p-values: ns, *, **, *** at the declared alpha and 0.01/0.001
thresholds. Untestable pairs retain null p-values and explicit reasons.

Automatic inference is declined for a colour-stratified marginal estimand,
wide-to-long data with possible pairing, or technical-replicate aggregation
unless the request supplies a structured design:

```json
{
  "inference_design": {
    "scope": "marginal",
    "independent_observational_units": true,
    "pairing": "none"
  }
}
```

The declaration is retained in the analysis. It does not implement a paired or
clustered test; such designs require supplied appropriate results. A declined
requested test makes the figure partial.

## Numerical implementation and independent QA

The runtime uses stdlib/NumPy/Matplotlib only. Student-t quantiles are cached;
regularized beta evaluation applies symmetry near x=1 and a checked continued
fraction, avoiding catastrophic loss for probabilities near one. Kruskal–Wallis
uses an explicit tie correction, and Dunn tests use pooled ranks rather than
separate re-ranking.

`pipeline.numerical_recheck` reconstructs values with stdlib arithmetic rather
than calling plotting statistics. Its t-based interval checks use a separate
adaptive Simpson density integration and bisection implementation. A chart with
no applicable independent checks fails QA instead of returning an unscored pass.
