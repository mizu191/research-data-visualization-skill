#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measured visual QA for fixed-canvas scientific figures.

Checks are derived from Matplotlib artists, not from renderer-authored prose.
The layout solver may change margins/wrapping/rotation, never the requested
physical canvas.  Unsolved collisions or missing glyphs are explicit failures.
"""
from __future__ import annotations

import hashlib
import math
import os
import re

import numpy as np
import matplotlib.font_manager as fm
from matplotlib.ft2font import FT2Font
from matplotlib.text import Text

import vizkit

_FONT_GLYPH_CACHE = {}


def _sha_array(values):
    arr = np.asarray(values, dtype=float)
    finite = np.nan_to_num(arr, nan=-999999.0, posinf=999999.0, neginf=-999999.0)
    rounded = np.round(finite, 8).tobytes()
    return hashlib.sha256(rounded).hexdigest()


def _role(fig, text):
    for ax in fig.axes:
        if text is ax.title or text is getattr(ax, "_left_title", None) or \
                text is getattr(ax, "_right_title", None):
            return "title"
        if text is ax.xaxis.label:
            return "xlabel"
        if text is ax.yaxis.label:
            return "ylabel"
        if text in ax.get_xticklabels():
            return "xtick"
        if text in ax.get_yticklabels():
            return "ytick"
        legend = ax.get_legend()
        if legend is not None and text in legend.get_texts():
            return "legend"
    return "annotation"


def _text_is_rendered(fig, text):
    """Exclude ticks outside the view interval: Matplotlib does not export them."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tick in list(axis.majorTicks) + list(axis.minorTicks):
                if text is tick.label1 or text is tick.label2:
                    try:
                        location = tick.get_loc()
                        lo, hi = sorted(axis.get_view_interval())
                        return tick.get_visible() and lo - 1e-12 <= location <= hi + 1e-12
                    except Exception:
                        return text.get_visible()
    return text.get_visible()


def _font_report(text_objects):
    missing = []
    font_files = {}
    fallbacks = []
    for text in text_objects:
        content = text.get_text()
        if not content or not content.strip():
            continue
        try:
            path = str(fm.findfont(text.get_fontproperties(), fallback_to_default=False))
        except Exception as exc:
            fallbacks.append({"text": content[:120], "reason": str(exc)})
            continue
        if path not in font_files:
            font_files[path] = vizkit.sha256_file(path)
        if path not in _FONT_GLYPH_CACHE:
            _FONT_GLYPH_CACHE[path] = {"font": FT2Font(path), "missing": {}}
        font = _FONT_GLYPH_CACHE[path]["font"]
        cache = _FONT_GLYPH_CACHE[path]["missing"]
        for char in sorted(set(content)):
            if char.isspace():
                continue
            codepoint = ord(char)
            if codepoint not in cache:
                cache[codepoint] = font.get_char_index(codepoint) == 0
            if cache[codepoint]:
                missing.append({"text": content[:120], "char": char,
                                "codepoint": f"U+{codepoint:04X}", "font": path})
    return {"missing_glyphs": missing, "missing_glyph_count": len(missing),
            "font_files": font_files, "font_resolution_errors": fallbacks,
            "ok": not missing and not fallbacks}


def inspect_figure(fig, min_font_size=6.0) -> dict:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width_px, height_px = fig.canvas.get_width_height()
    dpi = float(fig.dpi)
    texts = [obj for obj in fig.findobj(match=Text)
             if _text_is_rendered(fig, obj) and str(obj.get_text()).strip()]
    records, clipped, too_small = [], [], []
    boxes = []
    for text in texts:
        content = str(text.get_text())
        bbox = text.get_window_extent(renderer=renderer)
        record = {"role": _role(fig, text), "text": content,
                  "bbox_pt": [float(bbox.x0 * 72 / dpi), float(bbox.y0 * 72 / dpi),
                              float(bbox.x1 * 72 / dpi), float(bbox.y1 * 72 / dpi)],
                  "font_size_pt": float(text.get_fontsize())}
        records.append(record)
        boxes.append((text, bbox, record))
        if bbox.x0 < -0.75 or bbox.y0 < -0.75 or bbox.x1 > width_px + 0.75 or \
                bbox.y1 > height_px + 0.75:
            clipped.append(record)
        if text.get_fontsize() < min_font_size - 1e-8:
            too_small.append(record)
    overlaps = []
    for i, (text_a, box_a, rec_a) in enumerate(boxes):
        if box_a.width <= 0 or box_a.height <= 0:
            continue
        for text_b, box_b, rec_b in boxes[i + 1:]:
            if text_a is text_b:
                continue
            ix = min(box_a.x1, box_b.x1) - max(box_a.x0, box_b.x0)
            iy = min(box_a.y1, box_b.y1) - max(box_a.y0, box_b.y0)
            if ix > 1.0 and iy > 1.0:
                overlaps.append({"a": rec_a, "b": rec_b,
                                 "intersection_area_pt2": float(ix * iy * (72 / dpi) ** 2)})
    glyph = _font_report(texts)
    artist_manifest = []
    for index, ax in enumerate(fig.axes):
        lines = [{"vertices": len(line.get_xydata()),
                  "sha256": _sha_array(line.get_xydata())} for line in ax.lines]
        collections = []
        for collection in ax.collections:
            try:
                offsets = collection.get_offsets()
                count = int(len(offsets))
                digest = _sha_array(offsets) if count else None
            except Exception:
                count, digest = None, None
            collections.append({"offset_count": count, "sha256": digest})
        artist_manifest.append({"axes": index, "lines": lines,
                                "collections": collections, "patches": len(ax.patches)})
    return {"text_count": len(records), "text_records": records,
            "clipped_text": clipped, "clipped_text_count": len(clipped),
            "text_overlaps": overlaps, "text_overlap_count": len(overlaps),
            "below_minimum_font": too_small, "below_minimum_font_count": len(too_small),
            "glyphs": glyph, "artist_manifest": artist_manifest,
            "canvas_px": [width_px, height_px],
            "ok": not clipped and not overlaps and not too_small and glyph["ok"]}


def _wrap_title(fig, max_width_fraction=0.92):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width = fig.canvas.get_width_height()[0] * max_width_fraction
    changed = False
    for ax in fig.axes:
        titles = [ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)]
        for title in titles:
            if title is None:
                continue
            text = title.get_text()
            if not text or "\n" in text:
                continue
            if title.get_window_extent(renderer).width <= width:
                continue
            tokens = re.findall(r"\S+\s*|\s+", text)
            if len(tokens) <= 1:
                tokens = list(text)
            lines, current = [], ""
            for token in tokens:
                candidate = current + token
                title.set_text(candidate.strip())
                fig.canvas.draw()
                if title.get_window_extent(fig.canvas.get_renderer()).width > width and current:
                    lines.append(current.strip())
                    current = token.strip()
                else:
                    current = candidate
            if current:
                lines.append(current.strip())
            title.set_text("\n".join(lines))
            changed = True
    return changed


def _linear_rgb(rgb):
    values = np.asarray(rgb, dtype=float)
    return np.where(values <= 0.04045, values / 12.92,
                    ((values + 0.055) / 1.055) ** 2.4)


def _lab(rgb):
    linear = _linear_rgb(rgb)
    xyz = linear @ np.array([[0.4124564, 0.2126729, 0.0193339],
                             [0.3575761, 0.7151522, 0.1191920],
                             [0.1804375, 0.0721750, 0.9503041]]).T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    delta = 6.0 / 29.0
    transformed = np.where(xyz > delta ** 3, np.cbrt(xyz), xyz / (3 * delta ** 2) + 4.0 / 29.0)
    return np.array([116 * transformed[1] - 16,
                     500 * (transformed[0] - transformed[1]),
                     200 * (transformed[1] - transformed[2])])


def _linear_to_srgb(values):
    values = np.clip(values, 0, 1)
    return np.where(values <= 0.0031308, 12.92 * values,
                    1.055 * values ** (1 / 2.4) - 0.055)


def _minimum_color_distance(colors, transform=None):
    if len(colors) < 2:
        return None
    labs = [_lab(transform(c) if transform is not None else c) for c in colors]
    return float(min(np.linalg.norm(labs[i] - labs[j])
                     for i in range(len(labs)) for j in range(i + 1, len(labs))))


def audit_color(fig, fig_spec):
    colors = []
    for ax in fig.axes:
        for collection in ax.collections:
            try:
                for rgba in collection.get_facecolors():
                    if len(rgba) == 4 and rgba[3] > 0:
                        rgb = np.asarray(rgba[:3]) * rgba[3] + (1.0 - rgba[3])
                        if np.std(rgb) > 0.015 or float(np.mean(rgb)) < 0.85:
                            colors.append(rgb)
            except Exception:
                pass
        for patch in ax.patches:
            rgba = patch.get_facecolor()
            if len(rgba) == 4 and rgba[3] > 0:
                rgb = np.asarray(rgba[:3]) * rgba[3] + (1.0 - rgba[3])
                if np.std(rgb) > 0.015 or float(np.mean(rgb)) < 0.85:
                    colors.append(rgb)
    unique = []
    for color in colors:
        if not any(np.linalg.norm(color - old) < 1e-6 for old in unique):
            unique.append(color)
    matrices = {
        "deuteranopia": np.array([[0.367322, 0.860646, -0.227968],
                                  [0.280085, 0.672501, 0.047413],
                                  [-0.011820, 0.042940, 0.968881]]),
        "protanopia": np.array([[0.152286, 1.052583, -0.204868],
                                [0.114503, 0.786281, 0.099216],
                                [-0.003882, -0.048116, 1.051998]]),
        "tritanopia": np.array([[1.255528, -0.076749, -0.178779],
                                [-0.078411, 0.930809, 0.147602],
                                [0.004733, 0.691367, 0.303900]]),
    }
    transformed_distances = {}
    for name, matrix in matrices.items():
        transformed_distances[name] = _minimum_color_distance(
            unique, lambda rgb, m=matrix: _linear_to_srgb(m @ _linear_rgb(rgb)))
    gray = [np.array([vizkit.relative_luminance("#" + "".join(
        f"{int(round(channel * 255)):02X}" for channel in rgb))] * 3) for rgb in unique]
    family = fig_spec.get("chart_type")
    grouped = bool(fig_spec.get("group_col"))
    redundant = {
        "scatter": "marker shape", "scatter_with_fit": "marker shape and line style",
        "line_series": "marker shape and line style", "histogram": "hatch pattern",
        "bar_with_error_points": "dodged x position", "point_comparison": "dodged x position",
        "comparison_auto": "dodged x position", "boxplot_points": "dodged x position", "stacked_bar": "ordered segment position",
    }.get(family) if grouped else "not applicable without grouping"
    group_values = set()
    if fig_spec.get("group_col"):
        for row in fig_spec.get("data") or []:
            value = row.get(fig_spec["group_col"])
            group_values.add(("missing",) if value is None else ("value", str(value)))
    channel_limit_exceeded = grouped and len(group_values) > 8
    return {"actual_unique_colors": len(unique), "group_count": len(group_values),
            "minimum_delta_e_normal": _minimum_color_distance(unique),
            "minimum_delta_e_grayscale": _minimum_color_distance(gray),
            "minimum_delta_e_cvd": transformed_distances,
            "redundant_encoding": redundant,
            "heuristic_only": True,
            "note": "CVD matrices are screening heuristics; geometry and companion statistics remain authoritative.",
            "reason": ("more than 8 groups exceed the verified discrete colour/marker channels; "
                       "output is retained but marked partial") if channel_limit_exceeded else None,
            "ok": not grouped or (bool(redundant) and not channel_limit_exceeded)}


def solve_layout(fig, fig_spec) -> dict:
    """Deterministic fixed-canvas layout pass; returns measured QA evidence."""
    adjustments = []
    for iteration in range(3):
        try:
            fig.tight_layout(pad=0.55, w_pad=0.55, h_pad=0.55)
        except Exception as exc:
            adjustments.append(f"tight_layout warning: {type(exc).__name__}: {exc}")
        if _wrap_title(fig):
            adjustments.append("title wrapped to measured canvas width")
        report = inspect_figure(fig)
        report["color"] = audit_color(fig, fig_spec)
        report["ok"] = report["ok"] and report["color"]["ok"]
        if report["ok"]:
            report["layout_iterations"] = iteration + 1
            report["layout_adjustments"] = adjustments
            return report
        # Resolve horizontal tick collisions without reducing font size.
        if any(item["a"]["role"] == "xtick" or item["b"]["role"] == "xtick"
               for item in report["text_overlaps"]):
            for ax in fig.axes:
                for label in ax.get_xticklabels():
                    if label.get_visible() and label.get_text():
                        label.set_rotation(90)
                        label.set_ha("center")
                        label.set_va("top")
            adjustments.append("overlapping x tick labels rotated 90 degrees")
            continue
        # A final tight-layout pass can resolve wrapping/clipping; do not hide
        # any remaining failure.  The caller marks the figure partial.
    report = inspect_figure(fig)
    report["color"] = audit_color(fig, fig_spec)
    report["ok"] = report["ok"] and report["color"]["ok"]
    report["layout_iterations"] = 3
    report["layout_adjustments"] = adjustments
    return report
