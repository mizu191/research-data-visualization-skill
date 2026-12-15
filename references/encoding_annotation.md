# Encoding, annotation and readability rules

## Visual encoding

- Position on a common scale is the primary channel for the main comparison.
- Length (bars) is used for magnitude against a zero baseline.
- Colour encodes a grouping variable only; it is never the sole channel for
  magnitude.  Use a second channel (marker shape) when the group count is ≤ 7.
- Facets (small multiples) are used when the group count exceeds 8, instead of
  forcing many colours into one panel.
- Angle and area are never used to encode magnitude.

## Colour

- Categorical palette: Okabe-Ito (colour-blind safe).  When grayscale fidelity
  matters, colours are assigned by grayscale luminance order so a monochrome
  print preserves category order (`vizkit.grayscale_ordered_colors`).
- Sequential/diverging: heatmaps use a diverging map fixed to [-1, 1].
- Legend is omitted for a single series; otherwise it carries the dictionary
  label (and is dropped when it would be empty).

## Axes and scales

- Axis labels are `label (unit)`; no unit → label only.
- Bars and stacked bars start at 0.  Tick limits cover the tallest bar plus its
  error bar.
- A log scale is used only when the data spans orders of magnitude and the case
  requires it; it is never used to make a small effect look large.
- Dual axes are avoided; if a case requires two scales, both are labelled and
  the choice is recorded, otherwise a single axis is used.

## Error bars and significance

- Every error bar is declared: SD / SEM / 95% CI, and the definition is repeated
  in the caption.
- n=1 → SD/SEM/CI are undefined (`null`); the point is drawn without a bar.
- Significance markers are rendered only from results the case already provides
  (paired → bracket + annotation, single category → trailing letters).  The
  caption states the method and that no test was computed by this pipeline.

## Captions (self-contained)

A caption must let the reader interpret the figure without the body text:
what is plotted (axis quantities with units), the group encoding, n, the
statistical method, the error-bar definition, and any significance note.

## Readability at print size

- Base font size is derived from `min(width, 1.55·height)` so a wide, short
  figure does not inflate type that then becomes illegible when shrunk to one
  column.  Floor is 6 pt.
- Gridlines are off by default (avoid chartjunk); spines are light.
- Many categories: horizontal-friendly layout, taller canvas (capped), rotated
  labels, or smaller labels (never below 6 pt); each adaptation is recorded in
  `layout_adjustment`.
- Heatmaps: short dictionary names (unit parenthesised and stripped in cells),
  label rotation 45° → 90° as needed, cell values omitted when > 12 variables.
