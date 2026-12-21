# Encoding, annotation, and readability

## Visual channels

Position on a common scale is primary; bar length is judged from a zero baseline.
Colour encodes group membership but is reinforced by marker shape/line style,
hatch pattern, dodged position, or ordered stack position. Null membership is
shown as `(missing)` and is internally distinct from literal category strings.

The verified discrete colour/marker set supports eight groups. More groups are
not truncated, silently recycled as a successful encoding, or described as
faceted: the figure is retained with a partial status and explicit channel-limit
reason. Heatmaps use a fixed diverging scale and grey NA cells distinct from r=0.

`visual_qa.py` records actual alpha-composited colours, grayscale distances, and
heuristic CVD simulations. These are warnings/audits, not substitutes for marker
geometry, companion statistics, or visual inspection.

## Axes, intervals, and significance

Axis text is the dictionary label with unit in parentheses when available;
otherwise the raw column name is used. Dual axes and unjustified log scales are
not introduced. Tick limits include requested intervals and significance marks.

Every interval is named SD, SEM, or 95% CI in both analysis and caption. Undefined
n=1 intervals are omitted, never zero. Significance is drawn only from supplied
results or an explicitly requested documented test. Adjusted method and p-values
remain in analysis; a declined requested test prevents complete status.

## Captions and statistical tables

Captions identify plotted quantities, group encoding, n, interval definition, and
inference method. Scatter captions distinguish raw-only, pooled-fit, and
within-group-fit scopes. Grouped-fit captions report each group's own estimates.
Heatmap captions state pair-n ranges and NA semantics rather than implying a
common n. `captions.md` collects all final captions and warnings.

`figure_N_statistics.tsv` provides the precise values needed to check the figure:
comparison/boxplot statistics, overall and per-group fits, heatmap pairs,
histogram bins, repeated-x line means, stack cell states, or category counts.

## Fixed-size readability

Base font size scales with canvas but never below 6 pt. The layout solver measures
actual text bounds and adjusts margins, title wrapping, and tick rotation without
changing requested width/height. Centre and left/right panel titles all wrap.

Many categories receive a taller/rotated layout without truncation. Heatmaps use
short dictionary labels, wider automatic canvas only when width is not explicit,
and V1…Vn keys for large narrow matrices. Cell values are omitted above 16
variables; the complete numerical table is still delivered. Text colour inside
cells is selected using measured contrast, and NA is explicitly labelled.
