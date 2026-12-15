# Publication-grade export specifications

## Formats

Every figure is exported in three formats, regardless of which was requested:

| format | purpose | settings |
| --- | --- | --- |
| PDF | submission / print | TrueType fonts embedded (`pdf.fonttype=42`); vector |
| PNG | preview / pixel QA | ≥ 300 dpi (default 600) |
| SVG | editable source | `svg.fonttype=none` keeps text as editable `<text>` |

A requested format outside {PDF, PNG, SVG} (e.g. EMF) is recorded in
`format_gaps`; the default three formats are still delivered — never silently
dropped, never faked.

## Size and DPI

- Single-column width 89 mm; double-column 183 mm.  `venue`/`width_mm` map
  through `vizkit.resolve_width_mm`.
- DPI is `max(300, requested)`.  Vector formats are resolution-independent.

## Fonts

- Latin text uses DejaVu Sans (always available in matplotlib).
- CJK labels: a real CJK font is selected when present (Noto Sans CJK,
  WenQuanYi, SimHei, etc.).  If none exists, the limitation is recorded; tofu
  boxes are never silently accepted as success.
- Fonts are embedded in the PDF (checked by `validate_figures.py` looking for
  `/FontFile*`).

## Deterministic byte output

PDF `CreationDate/ModDate`, SVG `<dc:date>` and matplotlib's per-run random
path/clip ids are normalised, so two runs of the same case produce
byte-identical PDF/PNG/SVG.  This is what makes the "rerun on another machine"
claim checkable, not just asserted.

## Verification

`scripts/validate_figures.py` checks, per figure: PNG exists and is non-blank
(pixel variance), PDF is non-empty with embedded fonts, SVG retains editable
`<text>`.  It returns a per-figure report and a non-zero exit code on failure.
