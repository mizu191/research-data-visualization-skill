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
    parse_datetime, pairwise_significance, normality_heuristic,
)

# ---------------------------------------------------------------------------
# Chart routing
# ---------------------------------------------------------------------------

def route_chart(fig_req: dict, col_types: dict) -> dict:
    """Decide the concrete chart type and record the decision and rejected
    alternatives.  Returns a routing record, never mutates the request."""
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

    elif purpose == "correlation" and (variables or hint == "heatmap"):
        chart_type = "correlation_heatmap"
        reason = "correlation purpose over multiple variables -> heatmap"
        rejected.append("pie: composition not requested")

    elif purpose in ("comparison", "compare", "group", "difference"):
        if x_type == "categorical" and y_type == "continuous":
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
            chart_type = "scatter_with_fit"
            reason = "continuous-vs-continuous relationship -> scatter with optional fit"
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
            chart_type = "scatter_with_fit"
            reason = "fallback: two continuous variables -> scatter"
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
        gv = str(r.get(group_col)) if group_col and r.get(group_col) is not None else None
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
    max_n = max(len(v) for gvals in series.values() for v in gvals.values()) if series else 0

    if max_n < 3:
        return build_point_comparison(fig_spec)
    if max_n >= 10:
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
                stats[f"{c}" + (f"|{g}" if g else "")] = sample_stats(vals)
            if xs:
                ax.scatter(xs, ys, s=12, alpha=0.65, color=colors[g],
                           edgecolors="white", linewidths=0.3, zorder=3,
                           label=g if g else None)
            if means_x:
                ax.scatter(means_x, means_y, marker="_", s=120, linewidths=2,
                           color=colors[g], zorder=4)
                ax.plot(means_x, means_y, color=colors[g], lw=1.0, alpha=0.8, zorder=2)

        cats_used = [c for c in categories if c in used_cats]
        ax.set_xticks([cat_positions[c] for c in cats_used])
        ax.set_xticklabels(cats_used)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        if horizontal:
            ax.tick_params(axis="x", rotation=45)
        _finalize_axes(ax, xlabel, ylabel, fig_spec.get("title"), fig_spec.get("panel"))
        if gvals and gvals != [None]:
            ax.legend(title=fig_spec.get("group_label") or "", loc="best")

    caption = _comparison_caption(fig_spec, stats, "point comparison (raw points + mean)")
    return fig, {"stats": stats, "caption": caption,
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
                stats[f"{c}" + (f"|{g}" if g else "")] = st
                means.append(st["mean"])
                errs.append(st[err_key] if st[err_key] is not None else 0.0)
                offset = (si - (n_series - 1) / 2) * bar_w
                xs_pos.append(cat_positions[c] + offset)
                # raw points
                jittered = _jitter(np.full(len(vals), cat_positions[c] + offset),
                                   seed=stable_seed("bar", g, c))
                ax.scatter(jittered, vals, s=9, alpha=0.5, color=color_of[g],
                           edgecolors="none", zorder=4)
            if xs_pos:
                ax.bar(xs_pos, means, yerr=errs, width=bar_w, capsize=2.5,
                       color=color_of[g], alpha=0.85, zorder=3,
                       error_kw={"elinewidth": 0.8, "capthick": 0.8},
                       label=(g if g else None))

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
            if sig_info:
                ax.set_ylim(top=max(ax.get_ylim()[1], ymax * 1.25))
        _finalize_axes(ax, xlabel, ylabel, fig_spec.get("title"), fig_spec.get("panel"))
        if n_series > 1:
            ax.legend(title=fig_spec.get("group_label") or "", loc="best")

    err_desc = {"sd": "standard deviation (SD)", "se": "standard error of the mean (SEM)",
                "ci95": "95% confidence interval of the mean"}[err_kind]
    caption = _comparison_caption(fig_spec, stats, f"mean bar + {err_desc}")
    if sig_info:
        caption += (" " + (sig_info.get("method_note") or "significance markers shown") + ".")
    return fig, {"stats": stats, "caption": caption,
                 "significance": sig_info,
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
                stats[f"{c}" + (f"|{g}" if g else "")] = sample_stats(vals)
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
            if sig_info:
                ax.set_ylim(top=max(ax.get_ylim()[1], ymax * 1.25))
        _finalize_axes(ax, xlabel, ylabel, fig_spec.get("title"), fig_spec.get("panel"))
        if gvals != [None]:
            handles = [Patch(facecolor=color_of[g], alpha=0.55, edgecolor=color_of[g],
                             label=g) for g in gvals]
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
    if isinstance(sig, (dict, list)):
        return {"provided": True, "data": sig}
    # Compute across categories, pooling group values when a group channel exists.
    cat_values = {c: [] for c in categories}
    for gvals in series.values():
        for c, vals in gvals.items():
            cat_values.setdefault(c, []).extend(vals)
    groups = {c: v for c, v in cat_values.items() if v}
    if len(groups) < 2:
        return None
    return {"provided": False, "result": pairwise_significance(groups)}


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
    n = len(pairs)
    top = ymax
    step = max(1.0, (ymax * 0.06)) if ymax > 0 else 1.0
    for i, p in enumerate(pairs):
        a = str(p.get("a"))
        b = str(p.get("b"))
        label = str(p.get("label") or p.get("p_label") or "")
        if a not in cat_positions or b not in cat_positions:
            continue
        if not label:
            continue  # a pair that could not be tested (e.g. n=1) is not drawn
        x1, x2 = cat_positions[a], cat_positions[b]
        y = top + step * (i + 1)
        ax.plot([x1, x1, x2, x2], [y - step * 0.3, y, y, y - step * 0.3],
                color=color, lw=0.7)
        ax.text((x1 + x2) / 2.0, y, label,
                ha="center", va="bottom", fontsize=7)
    info["method_note"] = method_note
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
    rows = fig_spec["data"]
    x_col = fig_spec["x_col"]
    y_col = fig_spec["y_col"]
    group_col = fig_spec.get("group_col")
    fit_group = bool(fig_spec.get("fit_group"))

    xs = _numeric_values(rows, x_col)
    ys = _numeric_values(rows, y_col)
    if not xs or not ys:
        return None, {"error": "no finite x/y values for scatter"}

    width = fig_spec.get("width_mm", 89.0)
    height = fig_spec.get("height_mm", 70.0)
    fs = base_font_size_for(width, height)
    apply_theme(fig_spec.get("font_family", "DejaVu Sans"))
    rc_ctx = plt.rc_context({"font.size": fs, "axes.labelsize": fs,
                             "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1,
                             "legend.fontsize": fs - 1})

    xlabel = _axis_label(fig_spec.get("x_label", str(x_col)), fig_spec.get("x_unit"))
    ylabel = _axis_label(fig_spec.get("y_label", str(y_col)), fig_spec.get("y_unit"))

    # Pairwise-complete per group.
    groups = {}
    for r in rows:
        g = str(r.get(group_col)) if group_col and r.get(group_col) is not None else None
        xv = r.get(x_col)
        yv = r.get(y_col)
        if xv is None or yv is None:
            continue
        try:
            xf, yf = float(xv), float(yv)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(xf) and math.isfinite(yf)):
            continue
        groups.setdefault(g, []).append((xf, yf))

    gvals = sorted(set(k for k in groups.keys() if k is not None))
    if group_col and gvals:
        colors = grayscale_ordered_colors(gvals)
        markers = ["o", "s", "^", "D", "v", "<", ">", "P"]
        marker_of = {g: markers[i % len(markers)] for i, g in enumerate(gvals)}
    else:
        gvals = [None]
        colors = {None: "#0072B2"}
        marker_of = {None: "o"}

    overall_x = [p[0] for g in gvals for p in groups.get(g, [])]
    overall_y = [p[1] for g in gvals for p in groups.get(g, [])]
    overall_fit = ols_fit(overall_x, overall_y) if len(overall_x) >= 2 else {"n": 0}
    overall_corr = pearson_r(overall_x, overall_y) if len(overall_x) >= 3 else {"n": len(overall_x)}

    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)

        if not fit_group:
            band = confidence_band(overall_x, overall_y, overall_fit)
            if band.get("lower"):
                ax.fill_between(band["xs"], band["lower"], band["upper"],
                                color="#555555", alpha=0.18, linewidth=0, zorder=1)
            if overall_fit.get("slope") is not None:
                ax.plot(band["xs"], band["mean"], color="#222222", lw=1.2, zorder=2)

        for g in gvals:
            pts = groups.get(g, [])
            if not pts:
                continue
            gx = [p[0] for p in pts]
            gy = [p[1] for p in pts]
            ax.scatter(gx, gy, s=14, alpha=0.75, color=colors[g],
                       marker=marker_of[g], edgecolors="white", linewidths=0.4,
                       zorder=3, label=(g if g else None))
            if fit_group:
                gf = ols_fit(gx, gy)
                band = confidence_band(gx, gy, gf)
                if band.get("lower"):
                    ax.fill_between(band["xs"], band["lower"], band["upper"],
                                    color=colors[g], alpha=0.15, linewidth=0, zorder=1)
                if gf.get("slope") is not None:
                    ax.plot(band["xs"], band["mean"], color=colors[g], lw=1.2, zorder=2)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        _finalize_axes(ax, xlabel, ylabel, fig_spec.get("title"), fig_spec.get("panel"))
        if gvals != [None]:
            ax.legend(title=fig_spec.get("group_label") or "", loc="best")

    stats = {"overall_fit": overall_fit, "overall_pearson": overall_corr,
             "per_group": {g: {"fit": ols_fit(*zip(*groups[g])), "pearson": pearson_r(*zip(*groups[g]))}
                           for g in gvals if len(groups[g]) >= 3}}
    caption = _scatter_caption(fig_spec, overall_corr, overall_fit, fit_group)
    return fig, {"stats": stats, "caption": caption, "chart_family": "scatter_with_fit",
                 "layout_adjustment": []}


def _scatter_caption(fig_spec, corr, fit, fit_group):
    parts = [fig_spec.get("figure_id", ""), "scatter plot."]
    y_label = _axis_label(fig_spec.get("y_label") or fig_spec.get("y_col"),
                          fig_spec.get("y_unit"))
    x_label = _axis_label(fig_spec.get("x_label") or fig_spec.get("x_col"),
                          fig_spec.get("x_unit"))
    parts.append(f"{y_label} versus {x_label}.")
    if fig_spec.get("group_col"):
        parts.append(f"Colour and marker encode {fig_spec.get('group_label') or fig_spec.get('group_col')}.")
    if corr and corr.get("r") is not None:
        parts.append(f"Pearson r = {corr['r']:.3f} (n = {corr['n']}); "
                     f"OLS slope = {fit['slope']:.3g}, intercept = {fit['intercept']:.3g}, "
                     f"R^2 = {fit['r2']:.3f}." if fit.get('slope') is not None else "")
    if fit_group:
        parts.append("Fitted per group (OLS with 95% mean-confidence band).")
    else:
        parts.append("Fitted overall (OLS with 95% mean-confidence band).")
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

    # Pairwise-complete Pearson matrix.
    mat = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i == j:
                mat[i, j] = 1.0
            else:
                xi = _numeric_values(rows, variables[i])
                xj = _numeric_values(rows, variables[j])
                r = pearson_r(xi, xj)
                mat[i, j] = r["r"] if r["r"] is not None else np.nan

    short_names = []
    for v in variables:
        entry = fig_spec.get("dictionary", {}).get(v, {})
        label = entry.get("label") or entry.get("name") or v
        # strip bracketed unit for the cell label
        label = str(label)
        short = label.split("(")[0].strip() if "(" in label else label
        short_names.append(short)

    width = fig_spec.get("width_mm", 89.0)
    # Grow canvas with number of variables.
    height = min(220.0, max(60.0, n * 9.0 + 18.0))
    fs = base_font_size_for(width, height)
    apply_theme(fig_spec.get("font_family", "DejaVu Sans"))
    rc_ctx = plt.rc_context({"font.size": fs, "axes.labelsize": fs,
                             "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1})

    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)
        masked = np.ma.masked_invalid(mat)
        im = ax.imshow(masked, cmap=DIVERGING_CMAP, vmin=-1.0, vmax=1.0,
                       aspect="equal", interpolation="nearest")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        rot = 45 if n <= 10 else 90
        ax.set_xticklabels(short_names, rotation=rot, ha="right" if rot == 45 else "center")
        ax.set_yticklabels(short_names)
        # Cell values only when there is room.
        annotate = n <= 12
        for i in range(n):
            for j in range(n):
                v = mat[i, j]
                if np.isnan(v):
                    continue
                if annotate:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=max(5.0, fs - 2),
                            color="#111111" if abs(v) < 0.6 else "#ffffff")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Pearson r", fontsize=fs)
        cbar.ax.tick_params(labelsize=fs - 1)
        if fig_spec.get("title") or fig_spec.get("panel"):
            title = fig_spec.get("title") or ""
            ax.set_title(f"({fig_spec.get('panel')}) {title}".strip() if fig_spec.get("panel")
                         else title, loc="left", fontweight="bold")

    caption = (f"{fig_spec.get('figure_id', '')} Pearson correlation matrix over "
               f"{n} variables; pairwise-complete n; colour scale fixed to [-1, 1]. "
               "Constant variables or variable pairs with <3 complete observations "
               "are left blank (not zero).")
    # Store the matrix and sample sizes for validation.
    matrix_records = []
    for i in range(n):
        for j in range(i + 1, n):
            r = mat[i, j]
            xi = _numeric_values(rows, variables[i])
            xj = _numeric_values(rows, variables[j])
            pc = pearson_r(xi, xj)
            matrix_records.append({"x": variables[i], "y": variables[j],
                                   "r": (float(r) if not np.isnan(r) else None),
                                   "n": pc.get("n")})
    return fig, {"stats": {"matrix": {v: {variables[j]: (None if np.isnan(mat[i, j]) else float(mat[i, j]))
                                          for j in range(n)} for i, v in enumerate(variables)},
                           "records": matrix_records},
                 "caption": caption, "chart_family": "correlation_heatmap",
                 "layout_adjustment": [f"heatmap: {n} variables; canvas height {height:.1f} mm; "
                                       f"cell values {'shown' if annotate else 'omitted (too many)'}"]}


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
            xf = _mdates.date2num(_dtm.datetime.fromtimestamp(epoch))
            x_iso = str(xv)
        else:
            try:
                xf = float(xv)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(xf):
                continue
            x_iso = None
        pts.append((xf, yf, str(r.get(group_col)) if group_col else None, x_iso))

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

    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)
        for g in gvals:
            gpts = groups[g]
            gx = [p[0] for p in gpts]
            gy = [p[1] for p in gpts]
            ax.scatter(gx, gy, s=12, alpha=0.7, color=colors[g], zorder=3,
                       edgecolors="white", linewidths=0.3, label=(g if g else None))
            uniq = {}
            for x, y in gpts:
                uniq.setdefault(x, []).append(y)
            ux = sorted(uniq.keys())
            uy = [float(np.mean(uniq[x])) for x in ux]
            ax.plot(ux, uy, color=colors[g], lw=1.2, zorder=2)
        if x_is_datetime:
            _format_datetime_axis(ax, pts, width)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        _finalize_axes(ax, xlabel, ylabel, fig_spec.get("title"), fig_spec.get("panel"))
        if gvals != [None]:
            ax.legend(title=fig_spec.get("group_label") or "", loc="best")

    stats = {"n_points": len(pts), "x_min": pts[0][0], "x_max": pts[-1][0],
             "x_is_datetime": x_is_datetime}
    if x_is_datetime:
        stats["x_min_iso"] = pts[0][3]
        stats["x_max_iso"] = pts[-1][3]
    caption = (f"{fig_spec.get('figure_id', '')} line series of {ylabel} versus {xlabel}, "
               f"points sorted by {x_col}; repeated x values are shown as their mean trend "
               f"with the raw points retained (n = {len(pts)}).")
    return fig, {"stats": stats, "caption": caption, "chart_family": "line_series",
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
    width = fig_spec.get("width_mm", 89.0)
    height = fig_spec.get("height_mm", 70.0)
    fs = base_font_size_for(width, height)
    apply_theme(fig_spec.get("font_family", "DejaVu Sans"))
    rc_ctx = plt.rc_context({"font.size": fs, "axes.labelsize": fs,
                             "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1,
                             "legend.fontsize": fs - 1})

    xlabel = _axis_label(fig_spec.get("x_label", str(x_col)), fig_spec.get("x_unit"))

    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)
        if group_col:
            gvals = sorted(set(str(r.get(group_col)) for r in rows
                               if r.get(group_col) is not None))
            colors = grayscale_ordered_colors(gvals)
            for g in gvals:
                gvals_num = _numeric_values([r for r in rows if str(r.get(group_col)) == g], x_col)
                if gvals_num:
                    ax.hist(gvals_num, bins=n_bins, alpha=0.5, color=colors[g],
                            label=g, edgecolor="white", linewidth=0.4)
            ax.legend(title=fig_spec.get("group_label") or "", loc="best")
        else:
            ax.hist(values, bins=n_bins, alpha=0.8, color="#0072B2",
                    edgecolor="white", linewidth=0.4)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        _finalize_axes(ax, xlabel, "Count", fig_spec.get("title"), fig_spec.get("panel"))

    caption = (f"{fig_spec.get('figure_id', '')} histogram of {xlabel} "
               f"(Sturges bins, n = {len(values)}).")
    return fig, {"stats": {"n": len(values), "bins": n_bins,
                           **sample_stats(values)},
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
        v = r.get(comp_col) if comp_col else None
        if v is not None and str(v) not in comps:
            comps.append(str(v))

    table = {c: {g: 0.0 for g in comps} for c in categories}
    counts = {c: 0 for c in categories}
    for r in rows:
        c = str(r.get(x_col)) if r.get(x_col) is not None else None
        g = str(r.get(comp_col)) if comp_col and r.get(comp_col) is not None else None
        if c is None:
            continue
        try:
            val = float(r.get(y_col)) if r.get(y_col) is not None else 0.0
        except (TypeError, ValueError):
            continue
        if not math.isfinite(val):
            continue
        if g is None:
            continue
        table[c][g] += val
        counts[c] += 1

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
    colors = categorical_colors(len(comps))

    with rc_ctx:
        fig = _new_figure(width, height, fs)
        ax = fig.add_subplot(111)
        bottoms = np.zeros(len(categories))
        for ci, comp in enumerate(comps):
            vals = [table[c][comp] for c in categories]
            ax.bar(categories, vals, bottom=bottoms, color=colors[ci],
                   label=comp, alpha=0.85, edgecolor="white", linewidth=0.3)
            bottoms += np.array(vals)
        if horizontal:
            ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        _finalize_axes(ax, xlabel, ylabel, fig_spec.get("title"), fig_spec.get("panel"))
        ax.legend(title=fig_spec.get("group_label") or "", loc="best")

    caption = (f"{fig_spec.get('figure_id', '')} stacked bars of {ylabel} by {xlabel}, "
               f"composed of {comp_col}; bars start at zero and totals are the "
               f"sum of stacked segments.")
    return fig, {"stats": {"table": table, "n_per_category": counts},
                 "caption": caption, "chart_family": "stacked_bar",
                 "layout_adjustment": _layout_notes(len(categories), horizontal, width, height)}


# ---------------------------------------------------------------------------
# Category count
# ---------------------------------------------------------------------------

def build_category_count(fig_spec: dict):
    rows = fig_spec["data"]
    x_col = fig_spec["x_col"] or fig_spec.get("y_col")
    counts = {}
    for r in rows:
        v = r.get(x_col)
        if v is None:
            continue
        counts[str(v)] = counts.get(str(v), 0) + 1
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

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
    return fig, {"stats": {"counts": dict(items), "n_total": sum(vals)},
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
