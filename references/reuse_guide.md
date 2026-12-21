# Reuse guide: themes, journal sizes, and review checklist

Everything below is exported by the delivered scripts and can be reused without
running the whole pipeline. Paths are relative to the Skill root; add
`scripts/` to `sys.path` or import after installation.

## 1. Reusable functions

| Need | Function | Notes |
| --- | --- | --- |
| Chart recommendation | `plotting.route_chart(request, column_types)` | returns chart type, reason and rejected alternatives |
| Categorical colours | `vizkit.categorical_colors(n)` | Okabe–Ito palette, cycled above 8 series |
| Grayscale-ordered colours | `vizkit.grayscale_ordered_colors(labels)` | assigns colours by luminance so a monochrome print keeps category order |
| Correlation colour map | `vizkit.DIVERGING_CMAP` | diverging, intended for a fixed [-1, 1] scale |
| Luminance / contrast | `vizkit.relative_luminance`, `vizkit.contrast_ratio` | sRGB linearised; used for cell-text colour and audits |
| Journal width | `vizkit.resolve_width_mm(spec, default_mm=89)` | accepts a number, `"89 mm"`, `"1col"`, `"2col"`, or a venue key |
| Font size | `vizkit.base_font_size_for(width_mm, height_mm)` | scales with `min(width, 1.55 × height)`, floor 6 pt |
| Theme | `vizkit.apply_theme(font_family="DejaVu Sans")` | sets embedded-font PDF, editable-text SVG, light spines |
| Descriptive statistics | `vizkit.sample_stats(values)` | n, mean, SD (n−1), SEM, t-based 95% CI; undefined values are `None` |
| Correlation / regression | `vizkit.pearson_r`, `vizkit.ols_fit`, `vizkit.confidence_band` | band is undefined for residual df = 0 |
| Group tests | `vizkit.welch_t_test`, `vizkit.one_way_anova`, `vizkit.kruskal_wallis`, `vizkit.dunn_posthoc`, `vizkit.pairwise_significance` | pairwise results carry Holm-adjusted p-values |
| Deterministic export | `vizkit.save_figure(fig, out_base, dpi=600, formats=["pdf","png","svg"])` | fixed canvas, normalised metadata, hashes and expected pixels |
| Measured layout QA | `visual_qa.inspect_figure(fig)`, `visual_qa.solve_layout(fig, fig_spec)` | clipping, overlap, font floor, glyph coverage, artist hashes |
| File validation | `validate_figures.check_figure_files(figure, result_path)` | relocation-safe hash, DPI, size, font and text checks |

### Minimal reuse example

```python
import sys
sys.path.insert(0, "<skill-root>/scripts")
import matplotlib.pyplot as plt
import vizkit, visual_qa
from vizkit import apply_theme, base_font_size_for, categorical_colors, mm_to_inch, save_figure

apply_theme("DejaVu Sans")
series = {"control": [2.1, 2.4, 1.9], "low dose": [3.0, 3.3, 2.8], "high dose": [4.2, 4.6, 4.1]}
colors = dict(zip(series, categorical_colors(len(series))))
fig = plt.figure(figsize=(mm_to_inch(89), mm_to_inch(70)))
ax = fig.add_subplot(111)
for index, (name, values) in enumerate(series.items()):
    ax.scatter([index] * len(values), values, color=colors[name], label=name, zorder=3)
    ax.plot([index - 0.2, index + 0.2], [vizkit.sample_stats(values)["mean"]] * 2, color="#222222", lw=1.2)
ax.set_xticks(range(len(series)), list(series))
ax.set_ylabel("Response (mg)")
ax.legend(title="Treatment")
report = visual_qa.solve_layout(fig, {"chart_type": "scatter", "group_col": "treatment"})
assert report["ok"], report["layout_adjustments"]
save_figure(fig, "response_by_treatment", dpi=600)
```

## 2. Palette

| hex | name | use |
| --- | --- | --- |
| `#0072B2` | blue | first series |
| `#E69F00` | orange | second series |
| `#009E73` | green | third series |
| `#D55E00` | vermillion | fourth series |
| `#CC79A7` | reddish purple | fifth series |
| `#56B4E9` | sky blue | sixth series |
| `#F0E442` | yellow | seventh series |
| `#000000` | black | eighth series; also text and reference lines |

Colour is always paired with a second channel (marker shape, line style, hatch,
or position). Above eight groups the pipeline keeps the data but marks the
figure partial instead of recycling colours as if they were distinguishable.

## 3. Canvas and export defaults

| setting | default | how to change |
| --- | --- | --- |
| width | 89 mm | `width_mm`, `venue: "1col"` or `"2col"` (183 mm) |
| height | 70 mm | `height_mm`; some charts grow for many categories |
| PNG resolution | 600 dpi | `dpi` (minimum 300) |
| fonts | DejaVu Sans; a CJK font when installed | `font_family` or the case dictionary |
| minimum text | 6 pt | fixed; layout is adjusted rather than shrinking text |
| PDF / SVG | TrueType embedded; editable `<text>` | fixed by `apply_theme` |

Nature's guide gives 89 mm for one column and 183 mm for two columns with text
no smaller than 5 pt, so the 6 pt floor here is the stricter limit. [Nature final submission](https://www.nature.com/nature/for-authors/final-submission)
Science prints most figures at 5.5 cm (one column) or 12.0 cm (two columns);
pass those values as `width_mm`. [Science figure guidelines](https://www.jstor.org/stable/pdf/3082195.pdf)
Always confirm the current author guide of the target journal before submission.

## 4. Review checklist

Use this table to review any figure produced by the pipeline or by another tool.
"Evidence" names the file that answers the check.

| # | Check | Pass criterion | Evidence |
| --- | --- | --- | --- |
| 1 | Chart matches purpose and data types | unordered categories are not connected by lines; magnitude is not encoded by angle or area | `figures[].routing` |
| 2 | Axis labels and units | every axis shows a dictionary label and its unit in parentheses | figure, `chart_elements.axis_labels` |
| 3 | Scale | bars start at zero; log or dual axes only when requested and labelled | figure, `analysis.layout_adjustment` |
| 4 | Legend and series order | legend names match the plotted series; order is stable | figure, `data_to_visual_map` |
| 5 | Error bars | declared as SD, SEM or 95% CI in the caption; undefined intervals are absent, not zero | caption, `*_statistics.tsv` |
| 6 | Significance | method and correction named; adjusted p-values available; untestable pairs explained | `analysis.significance` |
| 7 | Colour scale | heatmaps span [-1, 1]; undefined cells are marked NA | figure, `analysis.stats.records` |
| 8 | Readability at print size | no text below 6 pt, no clipped or overlapping labels | `qa.visual` |
| 9 | Colour independence | groups differ in shape, style, hatch or position as well as colour | figure, `qa.visual.color` |
| 10 | Caption | states what is plotted, n, interval definition and test method | `captions.md`, `report.md` |
| 11 | Export | PDF with embedded fonts, PNG at 300 dpi or more, SVG with editable text, requested width | `qa.files` |
| 12 | Numbers | plotted statistics recompute from the delivered rows | `qa.numerical` |
| 13 | Provenance | cleaned table, row lineage, source hash and code version delivered | `evidence_map`, `*_lineage.json` |
| 14 | Replay | recorded command reproduces identical figure bytes from the output directory | `evidence_map.run_plan` |
| 15 | Honest status | missing values, outliers, declined tests and failures are listed, not hidden | `data_quality.json`, `uncertainty` |
