#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plotting: build publication-grade figures from a prepared figure spec.

Each builder is deterministic: given the same clean rows, dictionary and
request it produces the same marks, annotations and export.  Statistics are
recomputed here (never copied from an untrusted summary), which is what lets
``validate.py`` independently recheck every number.
"""
from __future__ import annotations

import math
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import Patch

from vizkit import (
    categorical_colors, grayscale_ordered_colors, DIVERGING_CMAP,
    sample_stats, pearson_r, ols_fit, confidence_band, _is_finite,
    apply_theme, mm_to_inch, base_font_size_for, height_for_categories,
    resolve_font, find_cjk_font_for_labels, sha256_text, stable_seed,
    parse_datetime, pairwise_significance, normality_heuristic, contrast_ratio,
)

# ---------------------------------------------------------------------------
# Chart routing
# ---------------------------------------------------------------------------

def canonicalize_request(fig_req: dict) -> dict:
    """Return one canonical request for both routing and figure construction.

    Accept column strings or ``{column|name|field|variable: ...}`` mappings and
    the common ``x_variable``/``colour``/``by`` spellings.  Performing this only
    once prevents the router and the builder from seeing different variables.
    """
    req = dict(fig_req or {})

    def col(*keys):
        for key in keys:
            value = req.get(key)
            if value is None:
                continue
            if isinstance(value, dict):
                for sub in ("column", "name", "field", "variable", "key"):
                    if value.get(sub) is not None:
                        return str(value[sub])
            elif str(value) != "":
                return str(value)
        return None

    req["x"] = col("x", "x_variable", "x_col")
    req["y"] = col("y", "y_variable", "y_col")
    req["group"] = col("group", "color", "colour", "by")
    req["component"] = col("component", "part")
    variables = req.get("variables") or req.get("variable_list")
    if variables is not None:
        if not isinstance(variables, list):
            variables = [variables]
        normalized = []
        for value in variables:
            if isinstance(value, dict):
                value = next((value.get(k) for k in
                              ("column", "name", "field", "variable", "key")
                              if value.get(k) is not None), None)
            if value is not None:
                normalized.append(str(value))
        req["variables"] = normalized
    return req


def route_chart(fig_req: dict, col_types: dict) -> dict:
    """Decide the concrete chart type and record the decision and rejected
    alternatives.  Returns a routing record, never mutates the request."""
    fig_req = canonicalize_request(fig_req)
    purpose = str(fig_req.get("purpose") or "").lower().strip()
    hint = str(fig_req.get("chart_hint") or fig_req.get("chart_type") or "").lower().strip()
    x = fig_req.get("x")
    y = fig_req.get("y")
    variables = fig_req.get("variables")
    group = fig_req.get("group")
    error_bar = str(fig_req.get("error_bar") or "none").lower()
    x_type = col_types.get(x) if x else None
    y_type = col_types.get(y) if y else None

    chart_type = None
    rejected = []
    reason = ""

    if hint in ("heatmap", "correlation_heatmap", "corr_heatmap", "correlation"):
        chart_type = "correlation_heatmap"
        reason = "explicit heatmap request for a correlation matrix"
        rejected.append("scatter: only two variables cannot show a full correlation matrix")

    elif hint in ("scatter", "scatter_with_fit"):
        chart_type = "scatter_with_fit" if fig_req.get("fit") or fig_req.get("fit_group") else "scatter"
        reason = "explicit scatter request; fit is a separate opt-in layer"
        rejected.append("line: unordered observations must not be connected")
    elif hint in ("hist", "histogram"):
        chart_type = "histogram"
        reason = "explicit histogram request"
        rejected.append("pie: distribution is not composition")
    elif hint in ("line", "line_series"):
        chart_type = "line_series"
        reason = "explicit ordered line-series request"
        rejected.append("bar: ordered trend is encoded by position and line")
    elif hint in ("stacked", "stacked_bar"):
        chart_type = "stacked_bar"
        reason = "explicit stacked composition request"
        rejected.append("pie: angle/area compare poorly")
    elif hint in ("count", "category_count", "bar_count"):
        chart_type = "category_count"
        reason = "explicit category-count request"
        rejected.append("pie: angle encoding avoided")
    elif hint in ("box", "boxplot", "boxplot_points"):
        chart_type = "boxplot_points"
        reason = "explicit boxplot request with raw observations retained"
        rejected.append("bar-only: hides distribution and sample size")
    elif hint in ("bar", "bar_with_error_points"):
        chart_type = "bar_with_error_points"
        reason = "explicit bar-with-interval request"
        rejected.append("pie: angle encoding avoided")

    elif purpose == "correlation" and (variables or hint == "heatmap"):
        chart_type = "correlation_heatmap"
        reason = "correlation purpose over multiple variables -> heatmap"
        rejected.append("pie: composition not requested")

    elif purpose in ("comparison", "compare", "group", "difference"):
        if not x and not y and variables:
            chart_type = ("bar_with_error_points" if error_bar in ("sd", "se", "ci95")
                          else "comparison_auto")
            reason = "explicit wide comparison columns -> long-form categorical comparison"
            rejected.append("pie: angle encodes magnitude poorly; use position/length")
            rejected.append("heatmap: a wide comparison is not a correlation request")
        elif x_type == "categorical" and y_type == "continuous":
            if error_bar in ("sd", "se", "ci95"):
                chart_type = "bar_with_error_points"
                reason = f"categorical-vs-continuous comparison with explicit {error_bar} error bars"
                rejected.append("pie: angle encodes magnitude poorly; use position/length")
                rejected.append("line: unordered categories must not be connected")
            else:
                # Decide by sample size at build time; record the family.
                chart_type = "comparison_auto"
                reason = "categorical-vs-continuous comparison; sample size selects points/box/bar"
                rejected.append("pie: unordered categorical comparison -> bars or points")
                rejected.append("line: unordered categories must not be connected")
        else:
            chart_type = "category_count"
            reason = "comparison without a continuous measure -> category counts"
            rejected.append("pie: angle encoding avoided")

    elif purpose in ("correlation", "relationship", "association", "scatter"):
        if x_type == "datetime" and y_type == "continuous":
            chart_type = "line_series"
            reason = "temporal x -> line series, sorted by time"
            rejected.append("bar: time series as grouped bars obscures the trend")
        elif x_type == "continuous" and y_type == "continuous":
            requested_fit = bool(fig_req.get("fit") or fig_req.get("fit_group") or
                                 fig_req.get("fit_by_group") or fig_req.get("fit_line"))
            chart_type = "scatter_with_fit" if requested_fit else "scatter"
            reason = ("continuous relationship -> scatter with explicitly requested OLS"
                      if requested_fit else
                      "continuous relationship -> observations only; OLS not requested")
            rejected.append("line: unordered observations must not be connected")
            rejected.append("bar: continuous x is not categorical")
        else:
            chart_type = "category_count"
            reason = "correlation request without two continuous variables"

    elif purpose in ("trend", "time", "time_series", "series") or \
            (x_type == "datetime" and y_type == "continuous"):
        chart_type = "line_series"
        reason = "ordered/temporal x -> line series, sorted by the ordering variable"
        rejected.append("bar: time series as grouped bars obscures the trend")

    elif purpose in ("distribution", "histogram", "density"):
        chart_type = "histogram"
        reason = "distribution of a continuous variable"
        rejected.append("pie: distribution is not composition")

    elif purpose in ("composition", "proportion", "stacked"):
        chart_type = "stacked_bar"
        reason = "parts of a whole -> stacked/grouped bars"
        rejected.append("pie: angle/area compare poorly; use length")

    elif purpose in ("count", "category", "categorical", "frequency"):
        chart_type = "category_count"
        reason = "categorical frequency -> sorted horizontal bars"
        rejected.append("pie: angle encoding avoided for category counts")

    else:
        # Fallback: infer from types.
        if x_type == "continuous" and y_type == "continuous":
            requested_fit = bool(fig_req.get("fit") or fig_req.get("fit_group") or
                                 fig_req.get("fit_by_group") or fig_req.get("fit_line"))
            chart_type = "scatter_with_fit" if requested_fit else "scatter"
            reason = "fallback: two continuous variables -> scatter; fit only if requested"
        elif x_type == "categorical" and y_type == "continuous":
            chart_type = "comparison_auto"
            reason = "fallback: categorical x continuous y -> comparison"
        else:
            chart_type = "category_count"
            reason = "fallback: default to category counts"

    return {
        "chart_type": chart_type,
        "reason": reason,
        "rejected": rejected,
        "purpose": purpose or None,
        "error_bar": error_bar if error_bar in ("sd", "se", "ci95") else None,
    }


# ---------------------------------------------------------------------------
# Shared small helpers
# ---------------------------------------------------------------------------

MISSING_GROUP = "\x00vizkit-missing-group"


def _group_key(value):
    return MISSING_GROUP if value is None else str(value)


def _display_group(value):
    return "(missing)" if value == MISSING_GROUP else str(value)


def _stat_key(category, group=None):
    # Structured components are escaped to prevent 'A|B' + 'C' collisions.
    def esc(value):
        return str(value).replace("\\", "\\\\").replace("|", "\\|")
    return esc(category) + ("|" + esc(_display_group(group))
                            if group is not None else "")


def _column_values(rows: list[dict], col: str) -> list:
    return [r.get(col) for r in rows if r.get(col) is not None]


def _numeric_values(rows: list[dict], col: str) -> list[float]:
    out = []
    for r in rows:
        v = r.get(col)
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


def _paired_numeric_values(rows: list[dict], x_col: str, y_col: str) -> tuple[list[float], list[float]]:
    """Complete pairs from the same rows; never drop x and y independently."""
    xs, ys = [], []
    for r in rows:
        try:
            x = float(r.get(x_col))
            y = float(r.get(y_col))
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            xs.append(x)
            ys.append(y)
    return xs, ys


def _label_and_unit(dictionary: dict, col: str, explicit_label: str | None,
                    explicit_unit: str | None) -> tuple[str, str | None]:
    entry = dictionary.get(col, {}) if isinstance(dictionary, dict) else {}
    label = explicit_label or entry.get("label") or entry.get("name") or str(col)
    unit = explicit_unit or entry.get("unit")
    return str(label), (str(unit) if unit else None)


def _axis_label(label: str, unit: str | None) -> str:
    label = (label or "").strip()
    unit = (unit or "").strip()
    if not label:
        return ""
    if unit and not label.endswith(f"({unit})"):
        return f"{label} ({unit})"
    return label


def _jitter(x: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return x + rng.normal(0, 0.02, size=x.shape)


def _new_figure(width_mm: float, height_mm: float, font_size: float) -> plt.Figure:
    fig = plt.figure(figsize=(mm_to_inch(width_mm), mm_to_inch(height_mm)))
    return fig


def _finalize_axes(ax, xlabel: str, ylabel: str, title: str | None,
                   panel: str | None) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if panel:
        ax.set_title(f"({panel}) {title}" if title else f"({panel})",
                     loc="left", fontweight="bold")
    elif title:
        ax.set_title(title, loc="left")


# ---------------------------------------------------------------------------
# Comparison builders
# ---------------------------------------------------------------------------

def _box_statistics(values):
    arr = np.asarray(sorted(float(v) for v in values), dtype=float)
    q1, median, q3 = (float(v) for v in np.percentile(arr, [25, 50, 75],
                                                      method="linear"))
    iqr = q3 - q1
    low_fence, high_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    within = arr[(arr >= low_fence) & (arr <= high_fence)]
    result = sample_stats(arr.tolist())
    result.update({"q1": q1, "median": median, "q3": q3,
                   "whisker_low": float(within[0]), "whisker_high": float(within[-1]),
                   "outliers": arr[(arr < low_fence) | (arr > high_fence)].tolist(),
                   "rule": "Tukey 1.5*IQR; linear percentile interpolation; raw outliers retained"})
    return result


def _comparison_data(rows, x_col, y_col, group_col):
    """Group rows by (x, group) and return ordered categories plus values."""
    categories = []
    for r in rows:
        v = r.get(x_col)
        if v is not None and str(v) not in categories:
            categories.append(str(v))
    if not categories:
        return [], {}, None

    groups = {}
    for r in rows:
        xv = str(r.get(x_col)) if r.get(x_col) is not None else None
        if group_col:
            # Missing group membership is a visible, documented category rather
            # than a silent reason to remove the observation from the figure.
            gv = _group_key(r.get(group_col))
        else:
            gv = None
        yv = r.get(y_col)
        if xv is None or yv is None:
            continue
        try:
            yf = float(yv)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(yf):
            continue
        key = (xv, gv)
        groups.setdefault(key, []).append(yf)

    series = {}  # group -> {cat: values}
    for (xv, gv), vals in groups.items():
        series.setdefault(gv, {})[xv] = vals
    return categories, series, group_col


def build_comparison_auto(fig_spec: dict):
    """Sample-size-aware comparison: points for tiny n, box for large n."""
    rows = fig_spec["data"]
    x_col = fig_spec["x_col"]
    y_col = fig_spec["y_col"]
    group_col = fig_spec.get("group_col")
    categories, series, _ = _comparison_data(rows, x_col, y_col, group_col)

    all_vals = []
    for gvals in series.values():
        for v in gvals.values():
            all_vals.extend(v)
    if not all_vals:
        return None, {"error": "no numeric values for comparison"}
    sizes = [len(v) for gvals in series.values() for v in gvals.values() if v]
    min_n = min(sizes) if sizes else 0

    # A single large group must not force n=1 or n=2 groups into a boxplot.
    # Use raw points whenever any displayed group is too small for a boxplot.
    if min_n < 3:
        return build_point_comparison(fig_spec)
    if min_n >= 10:
        return build_boxplot_points(fig_spec)
    return build_point_comparison(fig_spec)


def build_point_comparison(fig_spec: dict):
    """Raw jitter points + mean marker; no error bar unless defined."""
    rows = fig_spec["data"]
    x_col = fig_spec["x_col"]
    y_col = fig_spec["y_col"]
    group_col = fig_spec.get("group_col")
    categories, series, _ = _comparison_data(rows, x_col, y_col, group_col)

    width = fig_spec.get("width_mm", 89.0)
    height = fig_spec.get("height_mm", 70.0)
    horizontal = len(categories) > 8
    height = height_for_categories(len(categories), height, horizontal=horizontal)
    fs = base_font_size_for(width, height)
    apply_theme(fig_spec.get("font_family", "DejaVu Sans"))
    rc_ctx = plt.rc_context({"font.size": fs, "axes.labelsize": fs,
                             "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1,
                             "legend.fontsize": fs - 1})

    xlabel = _axis_label(fig_spec.get("x_label", str(x_col)), fig_spec.get("x_unit"))
    ylabel = _axis_label(fig_spec.get("y_label", str(y_col)), fig_spec.get("y_unit"))

    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)

        if group_col:
            gvals = sorted(set(k for k in series.keys() if k is not None))
            colors = grayscale_ordered_colors(gvals) if gvals else {}
        else:
            gvals = [None]
            colors = {None: "#0072B2"}

        cat_positions = {c: i for i, c in enumerate(categories)}
        stats = {}
        used_cats = set()
        for g in gvals:
            xs = []
            ys = []
            means_x = []
            means_y = []
            for c in categories:
                vals = series.get(g, {}).get(c, [])
                if not vals:
                    continue
                used_cats.add(c)
                pos = cat_positions[c]
                jittered = _jitter(np.full(len(vals), pos), seed=stable_seed("point", g, c))
                xs.extend(jittered.tolist())
                ys.extend(vals)
                means_x.append(pos)
                means_y.append(float(np.mean(vals)))
                stats[_stat_key(c, g)] = sample_stats(vals)
            if xs:
                ax.scatter(xs, ys, s=12, alpha=0.65, color=colors[g],
                           edgecolors="white", linewidths=0.3, zorder=3,
                           label=_display_group(g) if g is not None else None)
            if means_x:
                ax.scatter(means_x, means_y, marker="_", s=120, linewidths=2,
                           color=colors[g], zorder=4)
                # Do not connect means across unordered categories: position and
                # point marks already encode the comparison without implying trend.

        cats_used = [c for c in categories if c in used_cats]
        ax.set_xticks([cat_positions[c] for c in cats_used])
        ax.set_xticklabels(cats_used)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        if horizontal:
            ax.tick_params(axis="x", rotation=45)
        sig_info = None
        if fig_spec.get("significance"):
            all_vals = [v for gvals2 in series.values() for vals in gvals2.values() for v in vals]
            ymax = max(all_vals) if all_vals else 0.0
            sig_info = _draw_significance_brackets(ax, fig_spec, series, categories,
                                                   cat_positions, ymax, "#333333")
            if sig_info and sig_info.get("y_top_required") is not None:
                ax.set_ylim(top=max(ax.get_ylim()[1], sig_info["y_top_required"]))
        _finalize_axes(ax, xlabel, ylabel, fig_spec.get("title"), fig_spec.get("panel"))
        if gvals and gvals != [None]:
            ax.legend(title=fig_spec.get("group_label") or "", loc="best")

    caption = _comparison_caption(fig_spec, stats, "point comparison (raw points + mean)")
    if sig_info:
        caption += (" " + (sig_info.get("method_note") or "significance markers shown") + ".")
    return fig, {"stats": stats, "caption": caption,
                 "significance": sig_info,
                 "chart_family": "point_comparison",
                 "layout_adjustment": _layout_notes(len(categories), horizontal, width, height)}


def build_bar_with_error_points(fig_spec: dict):
    rows = fig_spec["data"]
    x_col = fig_spec["x_col"]
    y_col = fig_spec["y_col"]
    group_col = fig_spec.get("group_col")
    categories, series, _ = _comparison_data(rows, x_col, y_col, group_col)
    err_kind = fig_spec.get("error_bar") or "sd"

    width = fig_spec.get("width_mm", 89.0)
    height = fig_spec.get("height_mm", 70.0)
    horizontal = len(categories) > 8
    height = height_for_categories(len(categories), height, horizontal=horizontal)
    fs = base_font_size_for(width, height)
    apply_theme(fig_spec.get("font_family", "DejaVu Sans"))
    rc_ctx = plt.rc_context({"font.size": fs, "axes.labelsize": fs,
                             "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1,
                             "legend.fontsize": fs - 1})

    xlabel = _axis_label(fig_spec.get("x_label", str(x_col)), fig_spec.get("x_unit"))
    ylabel = _axis_label(fig_spec.get("y_label", str(y_col)), fig_spec.get("y_unit"))
    err_key = {"sd": "sd", "se": "se", "ci95": "ci95"}.get(err_kind, "sd")

    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)

        gvals = sorted(set(k for k in series.keys() if k is not None))
        if group_col and gvals:
            n_series = len(gvals)
        else:
            gvals = [None]
            n_series = 1
        colors = categorical_colors(max(1, n_series))
        color_of = {g: colors[i] for i, g in enumerate(gvals)}

        cat_positions = {c: i for i, c in enumerate(categories)}
        bar_w = 0.7 / max(1, n_series)
        stats = {}
        used_cats = set()
        for si, g in enumerate(gvals):
            means = []
            errs = []
            xs_pos = []
            for c in categories:
                vals = series.get(g, {}).get(c, [])
                if not vals:
                    continue
                used_cats.add(c)
                st = sample_stats(vals)
                stats[_stat_key(c, g)] = st
                means.append(st["mean"])
                errs.append(st[err_key])
                offset = (si - (n_series - 1) / 2) * bar_w
                position = cat_positions[c] + offset
                first_bar = not xs_pos
                xs_pos.append(position)
                ax.bar([position], [st["mean"]], width=bar_w,
                       color=color_of[g], alpha=0.82, zorder=3,
                       edgecolor="#222222", linewidth=0.25,
                       label=(_display_group(g) if g is not None and first_bar else None))
                if st[err_key] is not None:
                    ax.errorbar([position], [st["mean"]], yerr=[st[err_key]],
                                fmt="none", ecolor="#222222", capsize=2.5,
                                elinewidth=0.8, capthick=0.8, zorder=5)
                jittered = _jitter(np.full(len(vals), position),
                                   seed=stable_seed("bar", g, c))
                ax.scatter(jittered, vals, s=9, alpha=0.62, color=color_of[g],
                           edgecolors="#222222", linewidths=0.2, zorder=4)

        cats_used = [c for c in categories if c in used_cats]
        ax.set_xticks([cat_positions[c] for c in cats_used])
        ax.set_xticklabels(cats_used)
        if horizontal:
            ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        sig_info = None
        if fig_spec.get("significance"):
            ymax = max((st["mean"] + (st[err_key] or 0.0)) for st in stats.values()) if stats else 0.0
            sig_info = _draw_significance_brackets(ax, fig_spec, series, categories,
                                                   cat_positions, ymax, "#333333")
            if sig_info and sig_info.get("y_top_required") is not None:
                ax.set_ylim(top=max(ax.get_ylim()[1], sig_info["y_top_required"]))
        _finalize_axes(ax, xlabel, ylabel, fig_spec.get("title"), fig_spec.get("panel"))
        if n_series > 1:
            ax.legend(title=fig_spec.get("group_label") or "", loc="best")

    err_desc = {"sd": "standard deviation (SD)", "se": "standard error of the mean (SEM)",
                "ci95": "95% confidence interval of the mean"}[err_kind]
    caption = _comparison_caption(fig_spec, stats, f"mean bar + {err_desc}")
    undefined_errors = [key for key, st in stats.items() if st.get(err_key) is None]
    if undefined_errors:
        caption += (" Error bars omitted where undefined (n<2): " +
                    ", ".join(undefined_errors) + ".")
    if sig_info:
        caption += (" " + (sig_info.get("method_note") or "significance markers shown") + ".")
    return fig, {"stats": stats, "caption": caption,
                 "significance": sig_info,
                 "undefined_error_groups": undefined_errors,
                 "error_bar": err_kind,
                 "chart_family": "bar_with_error_points",
                 "layout_adjustment": _layout_notes(len(categories), horizontal, width, height)}


def build_boxplot_points(fig_spec: dict):
    rows = fig_spec["data"]
    x_col = fig_spec["x_col"]
    y_col = fig_spec["y_col"]
    group_col = fig_spec.get("group_col")
    categories, series, _ = _comparison_data(rows, x_col, y_col, group_col)

    width = fig_spec.get("width_mm", 89.0)
    height = fig_spec.get("height_mm", 70.0)
    horizontal = len(categories) > 8
    height = height_for_categories(len(categories), height, horizontal=horizontal)
    fs = base_font_size_for(width, height)
    apply_theme(fig_spec.get("font_family", "DejaVu Sans"))
    rc_ctx = plt.rc_context({"font.size": fs, "axes.labelsize": fs,
                             "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1,
                             "legend.fontsize": fs - 1})

    xlabel = _axis_label(fig_spec.get("x_label", str(x_col)), fig_spec.get("x_unit"))
    ylabel = _axis_label(fig_spec.get("y_label", str(y_col)), fig_spec.get("y_unit"))

    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)

        gvals = sorted(set(k for k in series.keys() if k is not None))
        if group_col and gvals:
            color_of = grayscale_ordered_colors(gvals)
        else:
            gvals = [None]
            color_of = {None: "#0072B2"}

        cat_positions = {c: i for i, c in enumerate(categories)}
        stats = {}
        used_cats = set()
        bw = 0.7 / max(1, len(gvals))
        for si, g in enumerate(gvals):
            data = []
            positions = []
            for c in categories:
                vals = series.get(g, {}).get(c, [])
                if not vals:
                    continue
                used_cats.add(c)
                offset = (si - (len(gvals) - 1) / 2) * bw
                data.append(vals)
                positions.append(cat_positions[c] + offset)
                stats[_stat_key(c, g)] = _box_statistics(vals)
            bp = ax.boxplot(data, positions=positions, widths=bw * 0.8,
                            patch_artist=True, showfliers=False,
                            medianprops={"color": "#222222", "lw": 1.0},
                            whiskerprops={"lw": 0.8}, capprops={"lw": 0.8},
                            boxprops={"lw": 0.8})
            for patch in bp["boxes"]:
                patch.set_facecolor(color_of[g])
                patch.set_alpha(0.55)
                patch.set_edgecolor(color_of[g])
            for si2, (c, vals) in enumerate([(c, series.get(g, {}).get(c, []))
                                             for c in categories]):
                if not vals:
                    continue
                offset = (si - (len(gvals) - 1) / 2) * bw
                pos = cat_positions[c] + offset
                jittered = _jitter(np.full(len(vals), pos),
                                   seed=stable_seed("box", g, c))
                ax.scatter(jittered, vals, s=8, alpha=0.5, color=color_of[g],
                           edgecolors="none", zorder=4)

        cats_used = [c for c in categories if c in used_cats]
        ax.set_xticks([cat_positions[c] for c in cats_used])
        ax.set_xticklabels(cats_used)
        if horizontal:
            ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        sig_info = None
        if fig_spec.get("significance"):
            all_vals = [v for gvals in series.values() for vals in gvals.values() for v in vals]
            ymax = max(all_vals) if all_vals else 0.0
            sig_info = _draw_significance_brackets(ax, fig_spec, series, categories,
                                                   cat_positions, ymax, "#333333")
            if sig_info and sig_info.get("y_top_required") is not None:
                ax.set_ylim(top=max(ax.get_ylim()[1], sig_info["y_top_required"]))
        _finalize_axes(ax, xlabel, ylabel, fig_spec.get("title"), fig_spec.get("panel"))
        if gvals != [None]:
            handles = [Patch(facecolor=color_of[g], alpha=0.55, edgecolor=color_of[g],
                             label=_display_group(g)) for g in gvals]
            ax.legend(handles=handles, title=fig_spec.get("group_label") or "",
                      loc="best")

    caption = _comparison_caption(fig_spec, stats, "boxplot (median, IQR, whiskers) + raw points")
    if sig_info:
        caption += (" " + (sig_info.get("method_note") or "significance markers shown") + ".")
    return fig, {"stats": stats, "caption": caption,
                 "significance": sig_info, "chart_family": "boxplot_points",
                 "layout_adjustment": _layout_notes(len(categories), horizontal, width, height)}


def _comparison_caption(fig_spec, stats, family_desc):
    parts = [fig_spec.get("figure_id", ""), family_desc + "."]
    x_label = fig_spec.get("x_label") or fig_spec.get("x_col")
    y_label = _axis_label(fig_spec.get("y_label") or fig_spec.get("y_col"),
                          fig_spec.get("y_unit"))
    n_total = sum(s["n"] for s in stats.values() if isinstance(s, dict))
    parts.append(f"{y_label} versus {x_label}; total n = {n_total}.")
    if fig_spec.get("group_col"):
        parts.append(f"Colour encodes {fig_spec.get('group_label') or fig_spec.get('group_col')}.")
    err = fig_spec.get("error_bar")
    if err:
        err_desc = {"sd": "SD", "se": "SEM", "ci95": "95% CI"}[err]
        parts.append(f"Error bars: {err_desc}.")
    if fig_spec.get("significance"):
        parts.append("Pairwise significance, where computable, is marked on the chart; "
                     "the exact test, p-values and any correction are recorded in the "
                     "analysis file.")
    return " ".join(parts)


def _comparison_significance(fig_spec: dict, series: dict, categories: list) -> dict | None:
    """Resolve significance for a comparison figure.

    - A provided dict/list is passed through untouched (``provided=True``).
    - ``significance: true`` (or ``"auto"``) computes pairwise tests across the
      x-axis categories and returns the documented result (``provided=False``).
    """
    sig = fig_spec.get("significance")
    if not sig:
        return None
    if isinstance(sig, (dict, list)) and not (isinstance(sig, dict) and sig.get("compute")):
        return {"provided": True, "data": sig,
                "note": "provided significance; values were not recomputed"}
    ambiguous = []
    if fig_spec.get("group_col"):
        ambiguous.append("colour/group strata make a marginal estimand ambiguous")
    if fig_spec.get("wide_transform"):
        ambiguous.append("wide repeated measurements may be paired")
    if fig_spec.get("replicate_aggregation"):
        ambiguous.append("unit aggregation requires an explicit independence/design statement")
    design = fig_spec.get("inference_design")
    design_allows_marginal = (
        isinstance(design, dict) and design.get("scope") == "marginal" and
        design.get("independent_observational_units") is True and
        design.get("pairing", "none") in (None, "none", "unpaired"))
    if ambiguous and not design_allows_marginal:
        result = {"method": "not computed", "test": None, "pairs": [],
                  "reason": "; ".join(ambiguous) +
                            "; supply a structured marginal independent-unit inference_design "
                            "or supplied test results",
                  "design": "ambiguous", "inference_design": design}
        return {"provided": False, "result": result}
    cat_values = {c: [] for c in categories}
    for gvals in series.values():
        for c, vals in gvals.items():
            cat_values.setdefault(c, []).extend(vals)
    groups = {c: v for c, v in cat_values.items() if v}
    if len(groups) < 2:
        return None
    result = pairwise_significance(groups)
    if design is not None:
        result["inference_design"] = design
        result["design_note"] = ("Marginal x-category comparison computed under the explicit "
                                 "independent-unit, unpaired design declaration.")
    return {"provided": False, "result": result}


def _draw_significance_brackets(ax, fig_spec, series, categories, cat_positions,
                                ymax, color):
    """Draw significance brackets + labels above the plotted data."""
    info = _comparison_significance(fig_spec, series, categories)
    if not info:
        return info
    pairs = []
    method_note = ""
    if info["provided"]:
        data = info["data"]
        if isinstance(data, dict):
            pairs = data.get("pairs") or []
            method_note = str(data.get("method") or "provided significance")
        elif isinstance(data, list):
            pairs = data
    else:
        pairs = info["result"].get("pairs") or []
        method_note = info["result"].get("method") or "computed"
    values = [v for gvals in series.values() for vals in gvals.values() for v in vals]
    data_lo = min(values) if values else 0.0
    data_hi = max(values) if values else ymax
    span = data_hi - data_lo
    if span <= 0:
        span = max(abs(data_hi), 1.0)
    top = max(ymax, data_hi)
    step = span * 0.08
    drawn = 0
    for p in pairs:
        a = str(p.get("a"))
        b = str(p.get("b"))
        label = str(p.get("label") or p.get("p_label") or "")
        if a not in cat_positions or b not in cat_positions:
            continue
        if not label:
            continue  # a pair that could not be tested (e.g. n=1) is not drawn
        x1, x2 = cat_positions[a], cat_positions[b]
        drawn += 1
        y = top + step * drawn
        ax.plot([x1, x1, x2, x2], [y - step * 0.3, y, y, y - step * 0.3],
                color=color, lw=0.7)
        ax.text((x1 + x2) / 2.0, y, label,
                ha="center", va="bottom", fontsize=7)
    info["method_note"] = method_note
    info["drawn_pairs"] = drawn
    info["y_top_required"] = top + step * (drawn + 1) if drawn else None
    return info


def _layout_notes(n_categories, horizontal, width, height):
    notes = []
    if horizontal:
        notes.append(f"{n_categories} categories -> horizontal-friendly layout "
                     f"(rotation applied); canvas height {height:.1f} mm")
    return notes


# ---------------------------------------------------------------------------
# Scatter with fit
# ---------------------------------------------------------------------------

def build_scatter_with_fit(fig_spec: dict):
    """Scatter renderer with explicit, separately auditable observation/fit layers."""
    rows = fig_spec["data"]
    x_col, y_col = fig_spec["x_col"], fig_spec["y_col"]
    group_col = fig_spec.get("group_col")
    fit_requested = bool(fig_spec.get("fit"))
    fit_group = fit_requested and bool(fig_spec.get("fit_group"))
    show_band = bool(fig_spec.get("confidence_band", True))

    overall_x, overall_y = _paired_numeric_values(rows, x_col, y_col)
    if not overall_x:
        return None, {"error": "no complete finite x/y pairs for scatter"}

    groups = {}
    for row in rows:
        group = _group_key(row.get(group_col)) if group_col else None
        try:
            xv, yv = float(row.get(x_col)), float(row.get(y_col))
        except (TypeError, ValueError):
            continue
        if math.isfinite(xv) and math.isfinite(yv):
            groups.setdefault(group, []).append((xv, yv))

    gvals = sorted(groups, key=lambda g: (g == MISSING_GROUP, _display_group(g)))
    if group_col:
        colors = grayscale_ordered_colors(gvals)
        markers = ["o", "s", "^", "D", "v", "<", ">", "P"]
        linestyles = ["-", "--", "-.", ":", (0, (4, 1, 1, 1)), (0, (5, 2)),
                      (0, (1, 1)), (0, (3, 1, 1, 1, 1, 1))]
        marker_of = {g: markers[i] if i < len(markers) else "o" for i, g in enumerate(gvals)}
        linestyle_of = {g: linestyles[i] if i < len(linestyles) else "-" for i, g in enumerate(gvals)}
    else:
        colors = {None: "#0072B2"}
        marker_of, linestyle_of = {None: "o"}, {None: "-"}

    overall_corr = pearson_r(overall_x, overall_y)
    overall_fit = ols_fit(overall_x, overall_y) if fit_requested and not fit_group else None
    overall_band = (confidence_band(overall_x, overall_y, overall_fit)
                    if overall_fit and show_band else None)
    per_group = []
    layers = []
    for group in gvals:
        points = groups[group]
        gx, gy = [p[0] for p in points], [p[1] for p in points]
        gf = ols_fit(gx, gy) if fit_group else None
        band = confidence_band(gx, gy, gf) if gf and show_band else None
        record = {"group": _display_group(group), "is_missing": group == MISSING_GROUP,
                  "n": len(points), "pearson": pearson_r(gx, gy), "fit": gf,
                  "confidence_band": band}
        if group_col:
            per_group.append(record)
        layers.append({"kind": "raw_points", "group": record["group"], "n": len(points)})
        if fit_group:
            layers.append({"kind": "ols_fit", "group": record["group"],
                           "n": len(points), "defined": bool(gf and gf.get("slope") is not None),
                           "band_defined": bool(band and band.get("lower"))})

    width, height = fig_spec.get("width_mm", 89.0), fig_spec.get("height_mm", 70.0)
    fs = base_font_size_for(width, height)
    apply_theme(fig_spec.get("font_family", "DejaVu Sans"))
    xlabel = _axis_label(fig_spec.get("x_label", str(x_col)), fig_spec.get("x_unit"))
    ylabel = _axis_label(fig_spec.get("y_label", str(y_col)), fig_spec.get("y_unit"))
    with plt.rc_context({"font.size": fs, "axes.labelsize": fs,
                         "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1,
                         "legend.fontsize": fs - 1}):
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)
        if overall_fit is not None:
            band = overall_band
            if band and band.get("lower"):
                ax.fill_between(band["xs"], band["lower"], band["upper"],
                                color="#555555", alpha=0.18, linewidth=0, zorder=1)
            _draw_ols(ax, overall_x, overall_y, overall_fit, band, "#222222", "-")
            layers.append({"kind": "ols_fit", "group": None, "n": len(overall_x),
                           "defined": overall_fit.get("slope") is not None,
                           "band_defined": bool(band and band.get("lower"))})
        for index, group in enumerate(gvals):
            points = groups[group]
            gx, gy = [p[0] for p in points], [p[1] for p in points]
            ax.scatter(gx, gy, s=15, alpha=0.82, color=colors[group],
                       marker=marker_of[group], edgecolors="#222222", linewidths=0.28,
                       zorder=3, label=_display_group(group) if group_col else None)
            if fit_group:
                record = per_group[index]
                gf, band = record["fit"], record["confidence_band"]
                if band and band.get("lower"):
                    ax.fill_between(band["xs"], band["lower"], band["upper"],
                                    color=colors[group], alpha=0.14, linewidth=0, zorder=1)
                if gf:
                    _draw_ols(ax, gx, gy, gf, band, colors[group], linestyle_of[group])
        _finalize_axes(ax, xlabel, ylabel, fig_spec.get("title"), fig_spec.get("panel"))
        if group_col:
            ax.legend(title=fig_spec.get("group_label") or group_col, loc="best")

    stats = {"n_complete_pairs": len(overall_x), "overall_pearson": overall_corr,
             "overall_fit": overall_fit, "overall_confidence_band": overall_band,
             "fit_requested": fit_requested,
             "fit_scope": "group" if fit_group else ("overall" if fit_requested else "none"),
             "per_group": per_group}
    caption = _scatter_caption(fig_spec, stats)
    family = "scatter_with_fit" if fit_requested else "scatter"
    return fig, {"stats": stats, "caption": caption, "chart_family": family,
                 "layers": layers, "layout_adjustment": []}


def _draw_ols(ax, xs, ys, fit, band, color, linestyle):
    if fit.get("slope") is None:
        return
    if band and band.get("xs"):
        line_x, line_y = band["xs"], band["mean"]
    else:
        line_x = np.linspace(min(xs), max(xs), 100).tolist()
        line_y = (fit["slope"] * np.asarray(line_x) + fit["intercept"]).tolist()
    ax.plot(line_x, line_y, color=color, lw=1.2, ls=linestyle, zorder=2)


def _scatter_caption(fig_spec, stats):
    y_label = _axis_label(fig_spec.get("y_label") or fig_spec.get("y_col"), fig_spec.get("y_unit"))
    x_label = _axis_label(fig_spec.get("x_label") or fig_spec.get("x_col"), fig_spec.get("x_unit"))
    parts = [fig_spec.get("figure_id", ""), "scatter plot.",
             f"{y_label} versus {x_label}; complete pairs n = {stats['n_complete_pairs']}."]
    corr = stats["overall_pearson"]
    if corr.get("r") is not None:
        parts.append(f"Pooled Pearson r = {corr['r']:.4f}, p = {corr['p']:.3g} (supplementary).")
    if fig_spec.get("group_col"):
        parts.append(f"Colour and marker encode {fig_spec.get('group_label') or fig_spec.get('group_col')}.")
    if stats["fit_scope"] == "overall":
        fit = stats["overall_fit"]
        if fit.get("slope") is not None:
            r2_text = f"{fit['r2']:.4f}" if fit.get("r2") is not None else "undefined"
            parts.append(f"Overall OLS: slope = {fit['slope']:.4g}, intercept = "
                         f"{fit['intercept']:.4g}, R^2 = {r2_text}; 95% mean-confidence "
                         "band shown where residual df>0.")
        if fit.get("n", 0) <= 2:
            parts.append("The confidence band is undefined for n<=2.")
    elif stats["fit_scope"] == "group":
        parts.append("Within-group OLS lines and 95% mean-confidence bands (where df>0):")
        for record in stats["per_group"]:
            fit, corr_g = record["fit"], record["pearson"]
            text = f"{record['group']}: n={record['n']}"
            if corr_g.get("r") is not None:
                text += f", r={corr_g['r']:.4f}"
            if fit and fit.get("slope") is not None:
                r2_text = f"{fit['r2']:.4f}" if fit.get("r2") is not None else "undefined"
                text += (f", slope={fit['slope']:.4g}, intercept={fit['intercept']:.4g}, "
                         f"R^2={r2_text}")
                if record["n"] <= 2:
                    text += ", band undefined"
            parts.append(text + ".")
    else:
        parts.append("No regression line was requested; observations are shown without an implicit linear model.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Correlation heatmap
# ---------------------------------------------------------------------------

def build_correlation_heatmap(fig_spec: dict):
    rows = fig_spec["data"]
    variables = fig_spec.get("variables") or []
    if not variables:
        # Use all continuous columns.
        variables = [c for c in fig_spec.get("columns", [])
                     if fig_spec.get("col_types", {}).get(c) == "continuous"]
    variables = [v for v in variables if v in fig_spec.get("columns", [])]

    n = len(variables)
    if n < 2:
        return None, {"error": f"need >=2 continuous variables, got {n}"}

    # Pairwise-complete Pearson matrix.  Cache each pair result so the rendered
    # matrix and the machine-readable records use exactly the same complete rows.
    mat = np.full((n, n), np.nan)
    pair_stats = {}
    for i in range(n):
        for j in range(i, n):
            if i == j:
                xi = _numeric_values(rows, variables[i])
                defined = len(xi) >= 3 and float(np.std(xi, ddof=1)) > 0.0
                mat[i, j] = 1.0 if defined else np.nan
                pair_stats[(i, j)] = {"n": len(xi), "r": 1.0 if defined else None,
                                      "p": None,
                                      "reason": None if defined else "constant or n<3"}
            else:
                xi, xj = _paired_numeric_values(rows, variables[i], variables[j])
                pc = pearson_r(xi, xj)
                pair_stats[(i, j)] = pc
                value = pc["r"] if pc["r"] is not None else np.nan
                mat[i, j] = value
                mat[j, i] = value
    if not any(pair_stats[(i, j)].get("r") is not None
               for i in range(n) for j in range(i + 1, n)):
        return None, {"error": "no variable pair has a defined Pearson correlation"}

    short_names = []
    for v in variables:
        entry = fig_spec.get("dictionary", {}).get(v, {})
        label = entry.get("label") or entry.get("name") or v
        # strip bracketed unit for the cell label
        label = str(label)
        short = label.split("(")[0].strip() if "(" in label else label
        short_names.append(short)

    width = fig_spec.get("width_mm", 89.0)
    if not fig_spec.get("width_explicit") and n > 6:
        width = 183.0
    height = (fig_spec.get("height_mm", 70.0) if fig_spec.get("height_explicit")
              else min(240.0, max(70.0, n * 10.0 + 24.0)))
    use_keys = n > 10 and width < 140.0
    display_names = [f"V{i + 1}" for i in range(n)] if use_keys else short_names
    label_key = [{"key": display_names[i], "column": variables[i], "label": short_names[i]}
                 for i in range(n)]
    fs = base_font_size_for(width, height)
    apply_theme(fig_spec.get("font_family", "DejaVu Sans"))
    rc_ctx = plt.rc_context({"font.size": fs, "axes.labelsize": fs,
                             "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1})

    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)
        masked = np.ma.masked_invalid(mat)
        cmap = DIVERGING_CMAP.copy()
        cmap.set_bad("#C7C7C7", 1.0)  # undefined is visibly different from r=0
        im = ax.imshow(masked, cmap=cmap, vmin=-1.0, vmax=1.0,
                       aspect="equal", interpolation="nearest")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        rot = 45 if n <= 8 else 90
        ax.set_xticklabels(display_names, rotation=rot, ha="right" if rot == 45 else "center")
        ax.set_yticklabels(display_names)
        annotate = n <= 16
        for i in range(n):
            for j in range(n):
                value = mat[i, j]
                if np.isnan(value):
                    ax.text(j, i, "NA", ha="center", va="center",
                            fontsize=max(6.0, fs - 1), color="#333333")
                    continue
                if annotate:
                    rgba = cmap((value + 1.0) / 2.0)
                    hex_color = "#" + "".join(f"{int(round(c * 255)):02X}" for c in rgba[:3])
                    text_color = "#111111" if contrast_ratio("#111111", hex_color) >= \
                        contrast_ratio("#FFFFFF", hex_color) else "#FFFFFF"
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                            fontsize=max(6.0, fs - 1), color=text_color)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Pearson r", fontsize=fs)
        cbar.ax.tick_params(labelsize=fs - 1)
        if fig_spec.get("title") or fig_spec.get("panel"):
            title = fig_spec.get("title") or ""
            ax.set_title(f"({fig_spec.get('panel')}) {title}".strip() if fig_spec.get("panel")
                         else title, loc="left", fontweight="bold")

    matrix_records = []
    for i in range(n):
        for j in range(i + 1, n):
            value = mat[i, j]
            pc = pair_stats[(i, j)]
            matrix_records.append({"x": variables[i], "y": variables[j],
                                   "x_label": short_names[i], "y_label": short_names[j],
                                   "display_x": display_names[i], "display_y": display_names[j],
                                   "r": (float(value) if not np.isnan(value) else None),
                                   "n": pc.get("n"), "p": pc.get("p"),
                                   "reason": pc.get("reason")})
    ns = [record["n"] for record in matrix_records if record["n"] is not None]
    n_text = f"n={ns[0]} for all {len(ns)} pairs" if ns and len(set(ns)) == 1 else \
        f"pairwise n range={min(ns)}–{max(ns)}" if ns else "no defined pair n"
    caption = (f"{fig_spec.get('figure_id', '')} Pearson correlation matrix over {n} "
               f"variables ({len(matrix_records)} unique pairs; {n_text}); colour scale fixed "
               "to [-1, 1]. Grey NA cells denote constant/insufficient data, not zero. "
               "Full n/r/p values and label keys are supplied in the correlation table.")
    if use_keys:
        caption += " Keys: " + "; ".join(f"{x['key']}={x['label']}" for x in label_key) + "."
    diagonal = [{"variable": variables[i], "n": pair_stats[(i, i)].get("n"),
                 "r": pair_stats[(i, i)].get("r"), "reason": pair_stats[(i, i)].get("reason")}
                for i in range(n)]
    undefined_count = int(np.isnan(mat).sum())
    return fig, {"stats": {"matrix": {v: {variables[j]: (None if np.isnan(mat[i, j]) else float(mat[i, j]))
                                          for j in range(n)} for i, v in enumerate(variables)},
                           "records": matrix_records, "diagonal": diagonal,
                           "variables": variables, "label_key": label_key,
                           "n_min": min(ns) if ns else None, "n_max": max(ns) if ns else None},
                 "layers": [{"kind": "heatmap_cells", "defined": int(n * n - undefined_count),
                             "undefined": undefined_count}],
                 "caption": caption, "chart_family": "correlation_heatmap",
                 "layout_adjustment": [f"heatmap: {n} variables; fixed canvas {width:.1f}×{height:.1f} mm; "
                                       f"cell values {'shown' if annotate else 'omitted; companion table supplied'}; "
                                       f"label keys {'used' if use_keys else 'not needed'}"]}


# ---------------------------------------------------------------------------
# Line series
# ---------------------------------------------------------------------------

def build_line_series(fig_spec: dict):
    import matplotlib.dates as _mdates
    rows = fig_spec["data"]
    x_col = fig_spec["x_col"]
    y_col = fig_spec["y_col"]
    group_col = fig_spec.get("group_col")
    x_is_datetime = fig_spec.get("col_types", {}).get(x_col) == "datetime"

    pts = []
    for r in rows:
        xv, yv = r.get(x_col), r.get(y_col)
        if xv is None or yv is None:
            continue
        try:
            yf = float(yv)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(yf):
            continue
        if x_is_datetime:
            epoch = parse_datetime(xv)
            if epoch is None:
                continue
            # matplotlib dates are days since 0001-01-01, not epoch seconds.
            import datetime as _dtm
            xf = _mdates.date2num(_dtm.datetime.fromtimestamp(epoch, _dtm.timezone.utc))
            x_iso = str(xv)
        else:
            try:
                xf = float(xv)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(xf):
                continue
            x_iso = None
        group_value = None
        if group_col:
            group_value = _group_key(r.get(group_col))
        pts.append((xf, yf, group_value, x_iso))

    if not pts:
        return None, {"error": "no finite x/y values for line series"}
    pts.sort(key=lambda p: p[0])

    width = fig_spec.get("width_mm", 89.0)
    height = fig_spec.get("height_mm", 70.0)
    fs = base_font_size_for(width, height)
    apply_theme(fig_spec.get("font_family", "DejaVu Sans"))
    rc_ctx = plt.rc_context({"font.size": fs, "axes.labelsize": fs,
                             "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1,
                             "legend.fontsize": fs - 1})

    xlabel = _axis_label(fig_spec.get("x_label", str(x_col)), fig_spec.get("x_unit"))
    ylabel = _axis_label(fig_spec.get("y_label", str(y_col)), fig_spec.get("y_unit"))

    groups = {}
    for (xf, yf, g, _iso) in pts:
        groups.setdefault(g, []).append((xf, yf))
    gvals = sorted(set(k for k in groups.keys() if k is not None))
    if group_col and gvals:
        colors = grayscale_ordered_colors(gvals)
    else:
        gvals = [None]
        colors = {None: "#0072B2"}
    marker_cycle = ["o", "s", "^", "D", "v", "<", ">", "P"]
    line_cycle = ["-", "--", "-.", ":", (0, (4, 1, 1, 1)), (0, (5, 2)),
                  (0, (1, 1)), (0, (3, 1, 1, 1, 1, 1))]

    trend_records = []
    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)
        for gi, g in enumerate(gvals):
            gpts = groups[g]
            gx = [p[0] for p in gpts]
            gy = [p[1] for p in gpts]
            ax.scatter(gx, gy, s=12, alpha=0.76, color=colors[g], zorder=3,
                       marker=marker_cycle[gi] if gi < len(marker_cycle) else "o",
                       edgecolors="#222222", linewidths=0.25,
                       label=(_display_group(g) if g is not None else None))
            uniq = {}
            for x, y in gpts:
                uniq.setdefault(x, []).append(y)
            ux = sorted(uniq.keys())
            uy = [float(np.mean(uniq[x])) for x in ux]
            for x, y_mean in zip(ux, uy):
                trend_records.append({"group": _display_group(g) if g is not None else None,
                                      "x": x, "mean_y": y_mean, "n": len(uniq[x])})
            ax.plot(ux, uy, color=colors[g], lw=1.2,
                    ls=line_cycle[gi] if gi < len(line_cycle) else "-", zorder=2)
        if x_is_datetime:
            _format_datetime_axis(ax, pts, width)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        _finalize_axes(ax, xlabel, ylabel, fig_spec.get("title"), fig_spec.get("panel"))
        if gvals != [None]:
            ax.legend(title=fig_spec.get("group_label") or "", loc="best")

    stats = {"n_points": len(pts), "x_min": pts[0][0], "x_max": pts[-1][0],
             "x_is_datetime": x_is_datetime, "trend_records": trend_records,
             "group_n": {_display_group(g) if g is not None else "overall": len(groups[g])
                         for g in gvals}}
    if x_is_datetime:
        stats["x_min_iso"] = pts[0][3]
        stats["x_max_iso"] = pts[-1][3]
    caption = (f"{fig_spec.get('figure_id', '')} line series of {ylabel} versus {xlabel}, "
               f"points sorted by {x_col}; repeated x values are shown as their mean trend "
               f"with the raw points retained (n = {len(pts)}).")
    return fig, {"stats": stats, "caption": caption, "chart_family": "line_series",
                 "layers": [{"kind": "raw_points", "n": len(pts)},
                            {"kind": "repeated_x_mean_line", "n": len(trend_records)}],
                 "layout_adjustment": []}


def _format_datetime_axis(ax, pts, width_mm):
    """Format a datetime x-axis (values already in matplotlib date units)."""
    import matplotlib.dates as mdates
    xs = [p[0] for p in pts]
    lo, hi = min(xs), max(xs)
    span_days = hi - lo  # date units are days since 0001-01-01
    # Thin ticks by canvas width: roughly one tick per 22 mm.
    n_ticks = max(2, int(width_mm / 22.0))
    if span_days <= 2:
        loc = mdates.HourLocator(interval=max(1, int(np.ceil(span_days * 24 / n_ticks))))
        fmt = mdates.DateFormatter("%m-%d %H:%M")
    elif span_days <= 60:
        loc = mdates.DayLocator(interval=max(1, int(np.ceil(span_days / n_ticks))))
        fmt = mdates.DateFormatter("%m-%d")
    elif span_days <= 730:
        loc = mdates.MonthLocator(interval=max(1, int(np.ceil(span_days / 30 / n_ticks))))
        fmt = mdates.DateFormatter("%Y-%m")
    else:
        loc = mdates.YearLocator()
        fmt = mdates.DateFormatter("%Y")
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(fmt)
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(45 if span_days <= 60 else 0)
        lbl.set_ha("right")


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------

def build_histogram(fig_spec: dict):
    rows = fig_spec["data"]
    x_col = fig_spec["x_col"]
    group_col = fig_spec.get("group_col")
    values = _numeric_values(rows, x_col)
    if not values:
        return None, {"error": "no finite values for histogram"}

    n_bins = int(np.ceil(1 + np.log2(len(values)))) if len(values) > 1 else 1  # Sturges
    if len(values) > 1 and max(values) > min(values):
        bin_edges = np.linspace(min(values), max(values), n_bins + 1)
    else:
        center = float(values[0])
        bin_edges = np.linspace(center - 0.5, center + 0.5, n_bins + 1)
    width = fig_spec.get("width_mm", 89.0)
    height = fig_spec.get("height_mm", 70.0)
    fs = base_font_size_for(width, height)
    apply_theme(fig_spec.get("font_family", "DejaVu Sans"))
    rc_ctx = plt.rc_context({"font.size": fs, "axes.labelsize": fs,
                             "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1,
                             "legend.fontsize": fs - 1})

    xlabel = _axis_label(fig_spec.get("x_label", str(x_col)), fig_spec.get("x_unit"))

    hist_records = []
    hatches = ["", "//", "xx", "\\\\", "..", "++", "--", "oo"]
    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)
        if group_col:
            gvals = sorted({_group_key(r.get(group_col)) for r in rows},
                           key=lambda g: (g == MISSING_GROUP, _display_group(g)))
            colors = grayscale_ordered_colors(gvals)
            for gi, g in enumerate(gvals):
                gvals_num = _numeric_values(
                    [r for r in rows if _group_key(r.get(group_col)) == g], x_col)
                if gvals_num:
                    counts, _ = np.histogram(gvals_num, bins=bin_edges)
                    ax.hist(gvals_num, bins=bin_edges, alpha=0.48, color=colors[g],
                            label=_display_group(g), edgecolor="#222222", linewidth=0.3,
                            hatch=hatches[gi] if gi < len(hatches) else "")
                    for bi, count in enumerate(counts):
                        hist_records.append({"group": _display_group(g), "bin": bi,
                                             "left": float(bin_edges[bi]),
                                             "right": float(bin_edges[bi + 1]),
                                             "count": int(count), "n": len(gvals_num)})
            ax.legend(title=fig_spec.get("group_label") or group_col, loc="best")
        else:
            counts, _ = np.histogram(values, bins=bin_edges)
            ax.hist(values, bins=bin_edges, alpha=0.82, color="#0072B2",
                    edgecolor="#222222", linewidth=0.3)
            for bi, count in enumerate(counts):
                hist_records.append({"group": "overall", "bin": bi,
                                     "left": float(bin_edges[bi]),
                                     "right": float(bin_edges[bi + 1]),
                                     "count": int(count), "n": len(values)})
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        _finalize_axes(ax, xlabel, "Count", fig_spec.get("title"), fig_spec.get("panel"))

    caption = (f"{fig_spec.get('figure_id', '')} histogram of {xlabel}; shared Sturges bins, "
               f"n = {len(values)}, bin count = {len(bin_edges) - 1}. Per-group bin counts "
               "and edges are supplied in the statistics table.")
    return fig, {"stats": {"n": len(values), "bins": len(bin_edges) - 1,
                           "bin_edges": bin_edges.tolist(), "hist_records": hist_records,
                           **sample_stats(values)},
                 "layers": [{"kind": "histogram_bins", "n": len(hist_records)}],
                 "caption": caption, "chart_family": "histogram",
                 "layout_adjustment": []}


# ---------------------------------------------------------------------------
# Stacked bar
# ---------------------------------------------------------------------------

def build_stacked_bar(fig_spec: dict):
    rows = fig_spec["data"]
    x_col = fig_spec["x_col"]          # the "whole" grouping
    comp_col = fig_spec.get("group_col") or fig_spec.get("component_col")  # the parts
    y_col = fig_spec["y_col"]          # the numeric measure

    categories = []
    for r in rows:
        v = r.get(x_col)
        if v is not None and str(v) not in categories:
            categories.append(str(v))
    comps = []
    for r in rows:
        value = _group_key(r.get(comp_col)) if comp_col else None
        if comp_col and value not in comps:
            comps.append(value)
    if not categories or not comps or comp_col is None:
        return None, {"error": "stacked bars need non-empty whole and component columns"}
    display_counts = {}
    for component in comps:
        display = _display_group(component)
        display_counts[display] = display_counts.get(display, 0) + 1
    comp_labels = {}
    for component in comps:
        display = _display_group(component)
        comp_labels[component] = (f"{display} [null]" if component == MISSING_GROUP
                                  else f"{display} [value]") if display_counts[display] > 1 else display

    table = {c: {g: 0.0 for g in comps} for c in categories}
    observed = {c: {g: False for g in comps} for c in categories}
    counts = {c: 0 for c in categories}
    excluded = []
    for row_index, r in enumerate(rows):
        c = str(r.get(x_col)) if r.get(x_col) is not None else None
        g = _group_key(r.get(comp_col))
        if c is None:
            excluded.append({"row_index": row_index, "reason": "missing whole/category"})
            continue
        try:
            if r.get(y_col) is None:
                raise ValueError("missing numeric value")
            val = float(r.get(y_col))
        except (TypeError, ValueError) as exc:
            excluded.append({"row_index": row_index, "reason": str(exc)})
            continue
        if not math.isfinite(val):
            excluded.append({"row_index": row_index, "reason": "non-finite numeric value"})
            continue
        if val < 0:
            return None, {"error": "negative components are invalid for stacked composition",
                          "row_index": row_index, "value": val}
        table[c][g] += val
        observed[c][g] = True
        counts[c] += 1
    if sum(counts.values()) == 0:
        return None, {"error": "no finite stacked-bar observations", "excluded": excluded}

    purpose = str(fig_spec.get("purpose") or "").lower()
    normalize = purpose in ("proportion", "percentage", "share")
    plot_table = table
    if normalize:
        plot_table = {}
        for c in categories:
            total = sum(table[c].values())
            plot_table[c] = {g: (table[c][g] / total if total > 0 else None)
                             for g in comps}
    cell_states = [{"category": c, "component": comp_labels[g],
                    "source_component": None if g == MISSING_GROUP else str(g),
                    "is_missing": g == MISSING_GROUP,
                    "state": ("unobserved" if not observed[c][g] else
                              "true_zero" if table[c][g] == 0 else "observed"),
                    "raw_sum": table[c][g],
                    "plotted_value": plot_table[c][g]}
                   for c in categories for g in comps]
    display_table = {c: {comp_labels[g]: plot_table[c][g] for g in comps}
                     for c in categories}
    display_raw = {c: {comp_labels[g]: table[c][g] for g in comps}
                   for c in categories}

    width = fig_spec.get("width_mm", 89.0)
    height = fig_spec.get("height_mm", 70.0)
    horizontal = len(categories) > 8
    height = height_for_categories(len(categories), height, horizontal=horizontal)
    fs = base_font_size_for(width, height)
    apply_theme(fig_spec.get("font_family", "DejaVu Sans"))
    rc_ctx = plt.rc_context({"font.size": fs, "axes.labelsize": fs,
                             "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1,
                             "legend.fontsize": fs - 1})

    xlabel = _axis_label(fig_spec.get("x_label", str(x_col)), fig_spec.get("x_unit"))
    ylabel = ("Proportion" if normalize else
              _axis_label(fig_spec.get("y_label", str(y_col)), fig_spec.get("y_unit")))
    colors = categorical_colors(len(comps))

    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)
        undefined_categories = [c for c in categories
                                if all(plot_table[c][g] is None for g in comps)]
        for c in undefined_categories:
            ax.bar([c], [1.0], color="#E0E0E0", edgecolor="#777777", linewidth=0.3)
            ax.text(c, 0.5, "NA", ha="center", va="center", color="#333333")
        bottoms = np.zeros(len(categories))
        for ci, comp in enumerate(comps):
            vals = [(plot_table[c][comp] if plot_table[c][comp] is not None else 0.0)
                    for c in categories]
            ax.bar(categories, vals, bottom=bottoms, color=colors[ci],
                   label=comp_labels[comp], alpha=0.85, edgecolor="white", linewidth=0.3)
            bottoms += np.array(vals)
        if normalize:
            ax.set_ylim(0, 1)
        if horizontal:
            ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        _finalize_axes(ax, xlabel, ylabel, fig_spec.get("title"), fig_spec.get("panel"))
        ax.legend(title=fig_spec.get("group_label") or "", loc="best")

    caption = (f"{fig_spec.get('figure_id', '')} stacked bars of {ylabel} by {xlabel}, "
               f"composed of {comp_col}; bars start at zero. " +
               ("Segments are normalized within each category; a zero-total category "
                "has no defined proportion." if normalize else
                "Totals are the sum of stacked segments.") +
               (f" Excluded rows: {len(excluded)} (missing or non-finite values are not zero-imputed)."
                if excluded else ""))
    return fig, {"stats": {"table": display_table, "raw_sums": display_raw,
                           "normalized": normalize, "n_per_category": counts,
                           "excluded": excluded, "cell_states": cell_states,
                           "undefined_categories": undefined_categories},
                 "layers": [{"kind": "stacked_segments", "n": len(cell_states)}],
                 "caption": caption, "chart_family": "stacked_bar",
                 "layout_adjustment": _layout_notes(len(categories), horizontal, width, height)}


# ---------------------------------------------------------------------------
# Category count
# ---------------------------------------------------------------------------

def build_category_count(fig_spec: dict):
    rows = fig_spec["data"]
    x_col = fig_spec["x_col"] or fig_spec.get("y_col")
    counts = {}
    missing = 0
    for r in rows:
        v = r.get(x_col)
        if v is None:
            missing += 1
            continue
        counts[str(v)] = counts.get(str(v), 0) + 1
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if not items:
        return None, {"error": "no non-missing categories to count"}

    width = fig_spec.get("width_mm", 89.0)
    height = fig_spec.get("height_mm", 70.0)
    height = height_for_categories(len(items), height, horizontal=True)
    fs = base_font_size_for(width, height)
    apply_theme(fig_spec.get("font_family", "DejaVu Sans"))
    rc_ctx = plt.rc_context({"font.size": fs, "axes.labelsize": fs,
                             "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1})

    xlabel = fig_spec.get("x_label") or str(x_col)
    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)
        labels = [k for k, v in items]
        vals = [v for k, v in items]
        ypos = np.arange(len(labels))
        ax.barh(ypos, vals, color="#0072B2", alpha=0.85, edgecolor="white",
                linewidth=0.3)
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Count")
        ax.invert_yaxis()
        _finalize_axes(ax, "Count", xlabel, fig_spec.get("title"), fig_spec.get("panel"))

    caption = (f"{fig_spec.get('figure_id', '')} category counts of {xlabel}, "
               f"sorted descending (n = {sum(vals)}).")
    if missing:
        caption += f" Missing category values excluded and counted separately: {missing}."
    return fig, {"stats": {"counts": dict(items), "n_total": sum(vals),
                           "missing_excluded": missing},
                 "layers": [{"kind": "category_bars", "n": len(items)}],
                 "caption": caption, "chart_family": "category_count",
                 "layout_adjustment": _layout_notes(len(items), True, width, height)}


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

_BUILDERS = {
    "comparison_auto": build_comparison_auto,
    "point_comparison": build_point_comparison,
    "bar_with_error_points": build_bar_with_error_points,
    "boxplot_points": build_boxplot_points,
    "scatter_with_fit": build_scatter_with_fit,
    "scatter": build_scatter_with_fit,
    "correlation_heatmap": build_correlation_heatmap,
    "line_series": build_line_series,
    "histogram": build_histogram,
    "stacked_bar": build_stacked_bar,
    "category_count": build_category_count,
}


def build_figure(fig_spec: dict):
    """Build one figure; return (fig, analysis) or (None, error)."""
    chart_type = fig_spec.get("chart_type")
    builder = _BUILDERS.get(chart_type)
    if builder is None:
        return None, {"error": f"unsupported chart type: {chart_type}"}
    return builder(fig_spec)
