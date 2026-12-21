# Publication export and verification

## Fixed-canvas formats

Every figure exports all three formats, even if only a subset was requested:

| format | settings and check |
| --- | --- |
| PDF | vector, TrueType embedded (`pdf.fonttype=42`), MediaBox equal to requested physical size |
| PNG | ≥300 dpi, default 600, RGBA composited over white for non-blank QA, CRC and pixel/dimension checks |
| SVG | `svg.fonttype=none`, editable `<text>`, expected labels and dimensions verified |

An unsupported requested format is listed in `format_gaps` and makes the figure
partial; it is never replaced silently by an extension-only fake.

Single-column default width is 89 mm and double-column width is 183 mm. Explicit
`width_mm`/`height_mm` remains authoritative. Large heatmaps can select 183 mm
only when width was not explicitly fixed. Export never uses `bbox_inches=tight`;
layout changes margins and annotation arrangement, not canvas dimensions.
Expected PNG pixels follow Matplotlib's integer canvas conversion, including its
one-pixel floor behaviour where applicable.

## Fonts and measured layout

DejaVu Sans is the Latin default. A real installed CJK font is selected when
required. `visual_qa.py` resolves each text artist's font file and checks glyph
indices; missing glyphs or unresolved fonts prevent complete status. PDF font
program embedding is checked separately.

Text bounding boxes are measured on the actual figure for clipping, pairwise
overlap, and minimum 6 pt fonts. Centre, left panel, and right titles are wrapped
to measured width. Tick rotation and tight-layout margins are deterministic
fixed-canvas operations. Ticks outside the axis view interval are excluded from
QA because Matplotlib does not export them.

## Colour and artist evidence

The visual audit reads actual alpha-composited face colours and records normal,
grayscale, and heuristic CVD pairwise Lab distances. These matrices are screening
heuristics, not perception experiments. Redundant marker/line/hatch/position
encoding is recorded separately. More than eight discrete groups exceeds the
verified channel set and is marked partial without dropping observations.

Artist manifests record line vertex hashes, scatter offset hashes, collection
counts, and patch counts. Numerical statistics and geometry remain authoritative
over prose claims.

## Determinism and relocation

PDF dates, SVG dates, and per-run SVG IDs are normalized. Repeated runs with the
same data produce byte-identical PDF/PNG/SVG. Validators resolve both absolute
paths and paths relative to `result.json`, so the complete directory can move.

`validate_figures.py` rejects empty/all-error deliveries and checks every figure's
hash, PNG variance/CRC/DPI/physical size, PDF font/MediaBox, and SVG editable
expected text. `validate.py` additionally requires non-empty successful numerical
and visual QA and every declared output artifact.
