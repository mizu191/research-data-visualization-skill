#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pipeline: deterministic research-figure pipeline.

Usage:
    python3 pipeline.py --case /input/case.json --task /input/task.md --out /app/output

It reads the actual case and task files (never guessing from a dataset name),
resolves and cleans the data, routes each figure request to a chart type,
renders publication-grade PDF/PNG/SVG files, and writes a ``result.json`` that
keeps ``case_id`` and the case's ``output_contract`` fields plus reproducible
evidence.  A failure on one figure does not abort the others.
"""
from __future__ import annotations

import argparse
import copy
import functools
import datetime as _dt
import json
import math
import os
import platform
import re
import shlex
import shutil
import statistics
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# vizkit configures a writable MPLCONFIGDIR before importing matplotlib.
import vizkit
plt = vizkit.plt
from vizkit import (
    sha256_file, sha256_text, json_dumps, resolve_font, find_cjk_font_for_labels,
    apply_theme, MM_PER_INCH, needs_cjk,
)
from dataio import (
    Case, load_dataset, clean_dataset, write_tsv, infer_types,
    aggregate_technical_replicates,
    _first, _as_list, _is_missing,
)
import plotting
import analysis_plan
import visual_qa
import validate_figures as figure_validation

CODE_VERSION = "5.0.0"


def _now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def _write_result(out_dir: str, result: dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "result.json")
    with open(path, "w", encoding="utf-8") as f:
        f.write(json_dumps(result))
    return path


def _write_captions(out_dir, result):
    lines = [f"# Figure captions — {result.get('case_id', '')}", "",
             f"Overall status: {result.get('status', {}).get('overall', 'partial') if isinstance(result.get('status'), dict) else result.get('status')}",
             ""]
    for figure in result.get("figures") or []:
        lines.extend([f"## {figure.get('figure_id', 'Figure')}", "",
                      f"- Status: {figure.get('status')}",
                      f"- Chart family: {figure.get('chart_type') or 'not rendered'}",
                      f"- Statistics table: {figure.get('data_files', {}).get('statistics_tsv') or 'not produced'}",
                      "", figure.get("caption") or figure.get("error") or "No caption available.", ""])
        if figure.get("warnings"):
            lines.extend(["Warnings: " + "; ".join(figure["warnings"]), ""])
    path = os.path.join(out_dir, "captions.md")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    return path


def _write_artifact_manifest(out_dir):
    records = []
    for root, directories, names in os.walk(out_dir):
        directories.sort()
        for name in sorted(names):
            path = os.path.join(root, name)
            relative = os.path.relpath(path, out_dir)
            if relative == "artifact_manifest.json" or not os.path.isfile(path):
                continue
            records.append({"path": relative.replace(os.sep, "/"),
                            "bytes": os.path.getsize(path), "sha256": sha256_file(path)})
    path = os.path.join(out_dir, "artifact_manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        f.write(json_dumps({"version": CODE_VERSION, "root": ".", "files": records,
                            "file_count": len(records)}))
    return path


def _snapshot_code(out_dir: str) -> dict:
    """Copy the exact runnable code into the output and record its hashes."""
    code_dir = os.path.join(out_dir, "code")
    os.makedirs(code_dir, exist_ok=True)
    source_dir = os.path.dirname(os.path.abspath(__file__))
    evidence = {}
    for name in sorted(n for n in os.listdir(source_dir) if n.endswith(".py")):
        src = os.path.join(source_dir, name)
        if not os.path.isfile(src):
            continue
        dst = os.path.join(code_dir, name)
        same_file = os.path.abspath(src) == os.path.abspath(dst)
        if not same_file and os.path.exists(dst):
            try:
                same_file = os.path.samefile(src, dst)
            except OSError:
                same_file = False
        if not same_file:
            shutil.copyfile(src, dst)
        evidence[name] = {"path": f"code/{name}", "sha256": sha256_file(dst)}
    return evidence


def _write_replay_inputs(out_dir: str, raw_case: dict, plan: dict,
                         dictionary: dict, task_text: str) -> tuple[str, str | None]:
    """Write a relocatable replay case backed by the delivered source TSV."""
    replay = copy.deepcopy(raw_case)
    original_dataset = replay.get("dataset") if isinstance(replay.get("dataset"), dict) else {}
    dataset = {"name": original_dataset.get("name") or "source",
               "path": "source_data.tsv",
               "dictionary": list(dictionary.values())}
    for key in ("drop_duplicates",):
        if key in original_dataset:
            dataset[key] = original_dataset[key]
    replay_query = original_dataset.get("replay_query") or original_dataset.get("query")
    replay_table = original_dataset.get("replay_table") or original_dataset.get("table")
    replay_origin = original_dataset.get("replay_origin")
    original_path = str(original_dataset.get("path") or original_dataset.get("file") or "")
    if replay_origin is None and (replay_query or replay_table or
                                  original_path.lower().endswith((".db", ".sqlite", ".sqlite3", ".db3"))):
        replay_origin = "sqlite"
    if replay_query:
        dataset["replay_query"] = replay_query
    if replay_table:
        dataset["replay_table"] = replay_table
    if replay_origin:
        dataset["replay_origin"] = replay_origin
    replay["dataset"] = dataset
    replay["figure_requests"] = copy.deepcopy(plan.get("requests") or [])
    replay["output_contract"] = copy.deepcopy(raw_case.get("output_contract") or {})
    replay_path = os.path.join(out_dir, "replay_case.json")
    with open(replay_path, "w", encoding="utf-8") as f:
        f.write(json_dumps(replay))
    replay_task = None
    if task_text:
        replay_task = os.path.join(out_dir, "task_snapshot.md")
        with open(replay_task, "w", encoding="utf-8", newline="\n") as f:
            f.write(task_text)
    return replay_path, replay_task


def _bind_output_contract(result: dict, contract) -> None:
    """Expose every declared contract field and honestly bind unmet ones.

    Unknown fields are present with a null value rather than omitted or filled
    with fabricated content.  Any unmet field forces an honest partial status.
    """
    if not isinstance(contract, dict) or not contract:
        return
    # Common scientific deliverable names mapped to real artifacts produced by
    # this run.  These are references, not invented result payloads.
    artifact_aliases = {
        "cleaned_data": {"path": "cleaned_data.tsv"},
        "cleaned_table": {"path": "cleaned_data.tsv"},
        "source_data": {"path": "source_data.tsv"},
        "data_quality": {"path": "data_quality.json"},
        "data_dictionary": {"path": "data_dictionary.md"},
        "report": {"path": "report.md"},
        "captions": {"path": "captions.md"},
        "figure_collection": {"path": "all_figures.pdf"},
        "code": {"path": "code/", "entry_point": "code/pipeline.py"},
        "query_results": {"path": "source_data.tsv",
                          "query": (result.get("sources", {}).get("query") or
                                    result.get("sources", {}).get("replay_query"))},
    }
    binding = {}
    unmet_reasons = {}
    for key in contract.keys():
        if key in result:
            binding[key] = "produced"
        elif key in artifact_aliases and (
                key != "query_results" or
                result.get("sources", {}).get("query") or
                result.get("sources", {}).get("replay_query") or
                result.get("sources", {}).get("replay_origin") == "sqlite" or
                str(result.get("sources", {}).get("dataset_origin", "")).startswith("sqlite:")):
            result[key] = artifact_aliases[key]
            binding[key] = "produced_or_mapped"
        else:
            result[key] = None
            binding[key] = "unmet"
            unmet_reasons[key] = "not produced by this visualization pipeline"
    result["output_contract"] = {
        "declared": contract,
        "binding": binding,
        "unmet_reasons": unmet_reasons,
        "note": "Unmet fields are explicitly null; no missing result is fabricated.",
    }
    status = result.setdefault("status", {})
    if isinstance(status, dict):
        previous = status.get("unmet", [])
        status["unmet"] = list(dict.fromkeys(previous +
                                             [k for k, v in binding.items() if v == "unmet"]))
        if status["unmet"] and status.get("overall") == "complete":
            status["overall"] = "partial"
    # Honor the declared type literally.  Some official contracts require a
    # string status; retain the richer object under status_detail rather than
    # silently violating the contract or losing per-figure/unmet detail.
    if str(contract.get("status", "")).strip().lower() in ("string", "str") and \
            isinstance(result.get("status"), dict):
        result["status_detail"] = result["status"]
        result["status"] = result["status"].get("overall", "partial")


def _overall_of(result: dict) -> str:
    status = result.get("status")
    return status if isinstance(status, str) else str(status.get("overall", "error"))


# ---------------------------------------------------------------------------
# Figure spec assembly
# ---------------------------------------------------------------------------

def _resolve_column(req: dict, key: str, default=None):
    v = req.get(key)
    if v is None:
        return default
    if isinstance(v, dict):
        return _first(v, "column", "name", "field", "variable")
    return v


def build_fig_spec(req: dict, columns: list[str], rows: list[dict],
                   dictionary: dict, col_types: dict, routing: dict,
                   font_family: str, row_lineage: list[dict] | None = None) -> dict:
    req = plotting.canonicalize_request(req)
    row_lineage = row_lineage or [{"source_row_index": i} for i in range(len(rows))]
    x_col = _resolve_column(req, "x") or _resolve_column(req, "x_variable") or \
        _resolve_column(req, "x_col")
    y_col = _resolve_column(req, "y") or _resolve_column(req, "y_variable") or \
        _resolve_column(req, "y_col")
    group_col = _resolve_column(req, "group") or _resolve_column(req, "color") or \
        _resolve_column(req, "by")
    comp_col = _resolve_column(req, "component") or _resolve_column(req, "part")
    variables = req.get("variables") or req.get("variable_list")

    # Normalise variable list: may be a list of dicts or strings.
    if variables:
        variables = [(_first(v, "column", "name", "variable") if isinstance(v, dict) else v)
                     for v in _as_list(variables)]
        variables = [str(v) for v in variables if v is not None]
    else:
        variables = []

    referenced = {"x": x_col, "y": y_col, "group": group_col, "component": comp_col}
    missing_references = [f"{role}={value}" for role, value in referenced.items()
                          if value is not None and value not in columns]
    missing_references.extend(f"variables={value}" for value in variables
                              if value not in columns)
    if missing_references:
        raise ValueError("requested columns not found: " + ", ".join(missing_references))

    wide_transform = None
    if routing["chart_type"] in ("comparison_auto", "bar_with_error_points",
                                  "point_comparison", "boxplot_points") and \
            not x_col and not y_col and variables:
        missing = [v for v in variables if v not in columns]
        if missing:
            raise ValueError(f"wide comparison columns not found: {missing}")
        units = {str(dictionary.get(v, {}).get("unit")) for v in variables
                 if dictionary.get(v, {}).get("unit") is not None}
        if len(units) > 1:
            raise ValueError(f"wide comparison columns have incompatible units: {sorted(units)}")
        if not units and len(variables) > 1 and not req.get("allow_shared_scale"):
            raise ValueError("wide comparison unit compatibility is unknown; declare a shared "
                             "unit or set allow_shared_scale=true after scientific review")
        long_rows, long_lineage = [], []
        for i, row in enumerate(rows):
            for variable in variables:
                long_row = dict(row)
                long_row["__wide_variable__"] = variable
                long_row["__wide_value__"] = row.get(variable)
                long_rows.append(long_row)
                base = row_lineage[i] if i < len(row_lineage) else {"source_row_indices": [i]}
                long_lineage.append({**base, "wide_source_column": variable,
                                     "transform": f"wide-to-long: {variable}"})
        rows, row_lineage = long_rows, long_lineage
        x_col, y_col = "__wide_variable__", "__wide_value__"
        columns = list(columns) + [x_col, y_col]
        dictionary = dict(dictionary)
        dictionary[x_col] = {"column": x_col, "label": "Variable", "type": "categorical"}
        dictionary[y_col] = {"column": y_col, "label": "Value", "type": "continuous",
                             "unit": next(iter(units)) if units else None}
        col_types = dict(col_types)
        col_types[x_col], col_types[y_col] = "categorical", "continuous"
        wide_transform = {"source_columns": list(variables), "format": "wide-to-long"}
        variables = []

    if not x_col and variables and routing["chart_type"] in ("correlation_heatmap",):
        x_col = None
    if not x_col and not variables and routing["chart_type"] == "correlation_heatmap":
        # The analysis plan normally supplies this list; this branch is limited
        # to direct programmatic build_fig_spec use and is never a first-column
        # substitute for comparison/scatter axes.
        variables = [c for c in columns if col_types.get(c) == "continuous"]

    x_label = req.get("x_label") or req.get("xlabel")
    y_label = req.get("y_label") or req.get("ylabel")
    # Fall back to the data dictionary label, then the raw column name, so an
    # axis is never rendered with a "None" label.
    if not x_label:
        x_label = (dictionary.get(x_col, {}).get("label") if x_col else None) or x_col
    if not y_label:
        y_label = (dictionary.get(y_col, {}).get("label") if y_col else None) or y_col
    x_unit = req.get("x_unit") or req.get("unit_x") or \
        (dictionary.get(x_col, {}).get("unit") if x_col else None)
    y_unit = req.get("y_unit") or req.get("unit") or req.get("yunit") or \
        (dictionary.get(y_col, {}).get("unit") if y_col else None)
    group_label = req.get("group_label") or req.get("color_label") or \
        (dictionary.get(group_col, {}).get("label") if group_col else None)

    width_mm = vizkit.resolve_width_mm(req.get("width_mm") or req.get("venue") or
                                       req.get("column"), 89.0)
    height_mm = float(req.get("height_mm") or req.get("height") or 70.0)
    dpi = int(req.get("dpi") or 600)
    formats = _as_list(req.get("formats") or req.get("format") or ["pdf", "png", "svg"])
    formats = [f.lower().lstrip(".") for f in formats if f]

    # Error bar and fit flags.
    error_bar = str(req.get("error_bar") or "none").lower()
    if error_bar not in ("sd", "se", "ci95"):
        error_bar = None

    # Technical replicates: when the case names an experimental unit column,
    # average the repeats within each unit so SD/SEM/CI treat one unit as one
    # observation.  The aggregation is recorded so it is traceable, not silent.
    unit_col = _resolve_column(req, "unit_id") or _resolve_column(req, "replicate_unit") or \
        _resolve_column(req, "unit") or req.get("replicate_of")
    spec_data = rows
    spec_lineage = row_lineage
    replicate_agg = None
    if unit_col and unit_col in columns:
        value_cols = [c for c in (y_col, x_col) if c and col_types.get(c) == "continuous"]
        value_cols = [c for c in value_cols if c in columns]
        if value_cols:
            source_indices = [int(x.get("source_row_index",
                                        (x.get("source_row_indices") or [i])[0]))
                              for i, x in enumerate(row_lineage)]
            agg = aggregate_technical_replicates(
                rows, unit_col, value_cols,
                group_cols=[c for c in (x_col, group_col, comp_col)
                            if c and c != unit_col and c not in value_cols],
                source_indices=source_indices)
            spec_data = agg["rows"]
            spec_lineage = agg["row_lineage"]
            replicate_agg = {k: v for k, v in agg.items()
                             if k not in ("rows", "row_lineage")}

    spec = {
        "figure_id": str(req.get("figure_id") or req.get("id") or "F"),
        "purpose": req.get("purpose"),
        "chart_type": routing["chart_type"],
        "routing": routing,
        "title": req.get("title") or req.get("label"),
        "panel": req.get("panel"),
        "x_col": x_col, "y_col": y_col, "group_col": group_col,
        "component_col": comp_col, "variables": variables,
        "x_label": x_label, "y_label": y_label,
        "x_unit": x_unit, "y_unit": y_unit, "group_label": group_label,
        "error_bar": error_bar,
        "fit": bool(req.get("fit") is True or str(req.get("fit")).lower() in
                    ("ols", "linear", "true", "1") or req.get("fit_group") or
                    req.get("fit_by_group") or req.get("fit_line")),
        "fit_group": bool(req.get("fit_group") or req.get("fit_by_group")),
        "confidence_band": bool(req.get("confidence_band", True)),
        "significance": req.get("significance") or req.get("sig"),
        "inference_design": req.get("inference_design"),
        "width_mm": width_mm, "height_mm": height_mm, "dpi": dpi,
        "width_explicit": any(req.get(k) is not None for k in ("width_mm", "venue", "column")),
        "height_explicit": any(req.get(k) is not None for k in ("height_mm", "height")),
        "formats": formats,
        "font_family": font_family,
        "data": spec_data, "columns": columns, "col_types": col_types,
        "dictionary": dictionary,
        "row_lineage": spec_lineage,
        "wide_transform": wide_transform,
        "replicate_aggregation": replicate_agg,
    }
    return spec


# ---------------------------------------------------------------------------
# QA helpers
# ---------------------------------------------------------------------------

def png_is_blank(path: str) -> bool:
    try:
        arr = plt_read_rgb(path)
        if arr is None:
            return False
        return bool(np.std(arr) < 1e-3)
    except Exception:
        return False


def plt_read_rgb(path: str):
    import matplotlib.pyplot as plt
    try:
        return plt.imread(path)
    except Exception:
        return None


def file_checks(files: dict) -> dict:
    out = {}
    for fmt, meta in files.items():
        path = meta.get("path")
        ok = os.path.isfile(path) and os.path.getsize(path) > 0
        check = {"exists": ok, "bytes": os.path.getsize(path) if ok else 0}
        if ok and fmt == "png":
            check["non_blank"] = not png_is_blank(path)
        out[fmt] = check
    return out


def _chart_elements(fig_spec: dict, analysis: dict, saved: dict | None = None) -> dict:
    """Explicit, checkable list of chart-completeness elements for one figure.

    Each key maps to ``provided / not_applicable / missing`` so the verifier can
    confirm completeness without reverse-engineering the rendered figure.
    """
    chart_type = (analysis or {}).get("chart_family") or fig_spec.get("chart_type")
    stats = (analysis or {}).get("stats", {}) if isinstance(analysis, dict) else {}

    def has_axis_labels():
        if chart_type == "correlation_heatmap":
            return len(fig_spec.get("variables") or []) >= 2
        if chart_type in ("category_count", "histogram"):
            return bool(fig_spec.get("x_label") or fig_spec.get("x_col") or
                        fig_spec.get("y_col"))
        return bool(fig_spec.get("x_label") or fig_spec.get("x_col")) and \
            bool(fig_spec.get("y_label") or fig_spec.get("y_col"))

    def has_units():
        return bool(fig_spec.get("x_unit") or fig_spec.get("y_unit"))

    def has_legend():
        return bool(fig_spec.get("group_col") and stats)

    def error_bar_defined():
        return fig_spec.get("error_bar") in ("sd", "se", "ci95")

    def has_colorbar():
        return chart_type == "correlation_heatmap"

    def has_significance():
        if not isinstance(analysis, dict) or not analysis.get("significance"):
            return False
        sig = analysis["significance"]
        return sig.get("drawn_pairs", 1) > 0

    elements = {
        "axis_labels": "provided" if has_axis_labels() else "missing",
        "axis_ticks": "provided",
        "units": "provided" if has_units() else "not_applicable",
        "legend": "provided" if has_legend() else "not_applicable",
        "error_bars": ("provided" if error_bar_defined()
                       else ("not_applicable" if chart_type not in
                             ("bar_with_error_points", "point_comparison", "boxplot_points")
                             else "declared_in_caption")),
        "significance": ("provided" if has_significance()
                         else ("not_applicable" if not fig_spec.get("significance")
                               else "requested")),
        "colorbar": ("provided" if has_colorbar() else "not_applicable"),
        "caption": "provided" if (analysis or {}).get("caption") else "missing",
        "panel": ("provided" if fig_spec.get("panel")
                  else "not_applicable"),
        "export": {"formats": sorted((saved or {}).keys()),
                   "requested_formats": fig_spec.get("formats", []),
                   "dpi": fig_spec.get("dpi")},
    }
    return elements


def _numeric_check(name, expected, observed, tolerance=1e-10):
    if expected is None or observed is None:
        match = expected is None and observed is None
        diff = None
    else:
        diff = abs(float(expected) - float(observed))
        match = bool(diff <= tolerance * max(1.0, abs(float(expected))))
    return {"quantity": name, "reported": expected, "recomputed": observed,
            "absolute_difference": diff, "match": match}


def _stdlib_pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return n, None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return n, None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return n, sxy / math.sqrt(sxx * syy)


def _adaptive_simpson(func, a, b, tolerance=2e-11, depth=18):
    """Adaptive Simpson integration used only by the independent QA path."""
    def mid(a, b):
        return (a + b) / 2.0
    fa, fb, fm = func(a), func(b), func(mid(a, b))
    whole = (b - a) * (fa + 4.0 * fm + fb) / 6.0

    def recurse(a, b, fa, fm, fb, estimate, tol, remaining):
        m = mid(a, b)
        lm, rm = mid(a, m), mid(m, b)
        flm, frm = func(lm), func(rm)
        left = (m - a) * (fa + 4.0 * flm + fm) / 6.0
        right = (b - m) * (fm + 4.0 * frm + fb) / 6.0
        delta = left + right - estimate
        if remaining <= 0 or abs(delta) <= 15.0 * tol:
            return left + right + delta / 15.0
        return (recurse(a, m, fa, flm, fm, left, tol / 2.0, remaining - 1) +
                recurse(m, b, fm, frm, fb, right, tol / 2.0, remaining - 1))
    return recurse(a, b, fa, fm, fb, whole, tolerance, depth)


@functools.lru_cache(maxsize=512)
def _independent_t975(df):
    """Independent t quantile via density integration, not vizkit's beta code."""
    df = float(df)
    if not math.isfinite(df) or df <= 0:
        return None
    log_constant = (math.lgamma((df + 1.0) / 2.0) - math.lgamma(df / 2.0) -
                    0.5 * math.log(df * math.pi))

    def density(value):
        return math.exp(log_constant - (df + 1.0) / 2.0 * math.log1p(value * value / df))

    def cdf_positive(value):
        if value == 0:
            return 0.5
        return 0.5 + _adaptive_simpson(density, 0.0, value)

    lo, hi = 0.0, 2.0
    while cdf_positive(hi) < 0.975 and hi < 1e5:
        hi *= 2.0
    for _ in range(52):
        middle = (lo + hi) / 2.0
        if cdf_positive(middle) < 0.975:
            lo = middle
        else:
            hi = middle
    return (lo + hi) / 2.0


def _linear_percentile(sorted_values, probability):
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def numerical_recheck(analysis: dict, chart_type: str, fig_spec: dict | None = None) -> dict:
    """Independently reconstruct every reported visual primitive with stdlib math."""
    checks = []

    def add(target, reported, recomputed, tolerance=1e-10):
        checks.append({"target": target,
                       **_numeric_check(target, reported, recomputed, tolerance)})

    def flag(target, reported, recomputed=True):
        checks.append({"target": target, "reported": reported, "recomputed": recomputed,
                       "absolute_difference": None, "match": bool(reported == recomputed)})

    if not fig_spec:
        return {"checks": [], "check_count": 0, "independent": False, "all_match": False,
                "note": "figure data unavailable for independent recheck"}
    rows = fig_spec.get("data", [])
    stats = analysis.get("stats", {}) if isinstance(analysis, dict) else {}
    x_col, y_col, group_col = fig_spec.get("x_col"), fig_spec.get("y_col"), fig_spec.get("group_col")

    def numeric_pairs(subset, xc, yc):
        pairs = []
        for row in subset:
            try:
                x, y = float(row.get(xc)), float(row.get(yc))
            except (TypeError, ValueError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                pairs.append((x, y))
        return pairs

    def fit_values(pairs):
        if len(pairs) < 2:
            return None, None, None
        xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if not sxx:
            return None, None, None
        slope = sum((x - mx) * (y - my) for x, y in pairs) / sxx
        intercept = my - slope * mx
        residual = sum((y - slope * x - intercept) ** 2 for x, y in pairs)
        total = sum((y - my) ** 2 for y in ys)
        r2 = 1.0 - residual / total if total else None
        return slope, intercept, r2

    def check_fit(prefix, reported, pairs):
        slope, intercept, r2 = fit_values(pairs)
        add(prefix + " slope", reported.get("slope"), slope)
        add(prefix + " intercept", reported.get("intercept"), intercept)
        add(prefix + " R2", reported.get("r2"), r2)

    def check_band(prefix, band, pairs, fit):
        if not pairs or fit.get("slope") is None:
            flag(prefix + " band omitted", not band or not band.get("xs"))
            return
        if len(pairs) <= 2:
            flag(prefix + " df=0 band omitted", not band or not band.get("xs"))
            return
        if not band or not band.get("xs"):
            flag(prefix + " defined band present", False)
            return
        index = len(band["xs"]) // 2
        xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        slope, intercept, _ = fit_values(pairs)
        mse = sum((y - slope * x - intercept) ** 2 for x, y in pairs) / (len(pairs) - 2)
        grid_x = band["xs"][index]
        expected_mean = slope * grid_x + intercept
        se = math.sqrt(mse * (1.0 / len(pairs) + (grid_x - mx) ** 2 / sxx))
        margin = _independent_t975(len(pairs) - 2) * se
        add(prefix + " band mean", band["mean"][index], expected_mean)
        add(prefix + " band lower", band["lower"][index], expected_mean - margin, 2e-7)
        add(prefix + " band upper", band["upper"][index], expected_mean + margin, 2e-7)

    if chart_type in ("bar_with_error_points", "point_comparison", "boxplot_points",
                      "comparison_auto"):
        vectors = {}
        for row in rows:
            try:
                value = float(row.get(y_col))
            except (TypeError, ValueError):
                continue
            if row.get(x_col) is None or not math.isfinite(value):
                continue
            group = plotting._group_key(row.get(group_col)) if group_col else None
            key = plotting._stat_key(str(row.get(x_col)), group)
            vectors.setdefault(key, []).append(value)
        for key, reported in stats.items():
            if not isinstance(reported, dict) or "mean" not in reported:
                continue
            values = vectors.get(key, [])
            n = len(values)
            mean = statistics.mean(values) if values else None
            sd = statistics.stdev(values) if n >= 2 else None
            se = sd / math.sqrt(n) if sd is not None else None
            add(key + " n", reported.get("n"), n)
            add(key + " mean", reported.get("mean"), mean)
            add(key + " SD", reported.get("sd"), sd)
            add(key + " SEM", reported.get("se"), se)
            ci = se * _independent_t975(n - 1) if se is not None else None
            add(key + " CI95", reported.get("ci95"), ci, 2e-7)
            if chart_type == "boxplot_points":
                ordered = sorted(values)
                q1 = _linear_percentile(ordered, 0.25)
                median = _linear_percentile(ordered, 0.5)
                q3 = _linear_percentile(ordered, 0.75)
                iqr = q3 - q1
                within = [v for v in ordered if q1 - 1.5 * iqr <= v <= q3 + 1.5 * iqr]
                add(key + " Q1", reported.get("q1"), q1)
                add(key + " median", reported.get("median"), median)
                add(key + " Q3", reported.get("q3"), q3)
                add(key + " lower whisker", reported.get("whisker_low"), min(within))
                add(key + " upper whisker", reported.get("whisker_high"), max(within))

    elif chart_type in ("scatter", "scatter_with_fit"):
        pairs = numeric_pairs(rows, x_col, y_col)
        xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
        n, r = _stdlib_pearson(xs, ys)
        reported_corr = stats.get("overall_pearson") or {}
        add("scatter complete n", reported_corr.get("n"), n)
        add("scatter Pearson r", reported_corr.get("r"), r)
        scope = stats.get("fit_scope")
        if scope == "overall":
            check_fit("overall OLS", stats.get("overall_fit") or {}, pairs)
        else:
            flag("overall fit absent when not drawn", stats.get("overall_fit") is None)
        grouped = {}
        for row in rows:
            group = plotting._group_key(row.get(group_col)) if group_col else None
            pair = numeric_pairs([row], x_col, y_col)
            if pair:
                grouped.setdefault(group, []).extend(pair)
        for record in stats.get("per_group") or []:
            group = plotting.MISSING_GROUP if record.get("is_missing") else record.get("group")
            group_pairs = grouped.get(group, [])
            gx, gy = [p[0] for p in group_pairs], [p[1] for p in group_pairs]
            gn, gr = _stdlib_pearson(gx, gy)
            name = f"group {record.get('group')}"
            add(name + " n", record.get("n"), gn)
            add(name + " r", (record.get("pearson") or {}).get("r"), gr)
            if scope == "group":
                check_fit(name + " OLS", record.get("fit") or {}, group_pairs)
                check_band(name, record.get("confidence_band"), group_pairs,
                           record.get("fit") or {})
            else:
                flag(name + " fit absent", record.get("fit") is None)
        if scope == "overall":
            check_band("overall", stats.get("overall_confidence_band"), pairs,
                       stats.get("overall_fit") or {})
            flag("overall fit marked requested", stats.get("fit_requested"), True)
        elif scope == "none":
            flag("no fit layers reported", all(layer.get("kind") != "ols_fit"
                                               for layer in analysis.get("layers") or []))

    elif chart_type == "correlation_heatmap":
        for record in stats.get("records") or []:
            pairs = numeric_pairs(rows, record["x"], record["y"])
            n, r = _stdlib_pearson([p[0] for p in pairs], [p[1] for p in pairs])
            add(f"{record['x']} vs {record['y']} n", record.get("n"), n)
            add(f"{record['x']} vs {record['y']} r", record.get("r"), r)
            p = record.get("p")
            flag(f"{record['x']} vs {record['y']} valid p",
                 p is None or (isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p <= 1))
        for record in stats.get("diagonal") or []:
            values = []
            for row in rows:
                try:
                    value = float(row.get(record["variable"]))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    values.append(value)
            sd = statistics.stdev(values) if len(values) >= 2 else None
            expected_r = 1.0 if len(values) >= 3 and sd and sd > 0 else None
            add(record["variable"] + " diagonal n", record.get("n"), len(values))
            add(record["variable"] + " diagonal r", record.get("r"), expected_r)
        matrix = stats.get("matrix") or {}
        for a, row_values in matrix.items():
            for b, value in row_values.items():
                add(f"matrix symmetry {a}/{b}", value, (matrix.get(b) or {}).get(a))

    elif chart_type == "histogram":
        edges = stats.get("bin_edges") or []
        values_by_group = {}
        for row in rows:
            try:
                value = float(row.get(x_col))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                group = plotting._display_group(plotting._group_key(row.get(group_col))) \
                    if group_col else "overall"
                values_by_group.setdefault(group, []).append(value)
        for record in stats.get("hist_records") or []:
            values = values_by_group.get(record["group"], [])
            left, right = record.get("left"), record.get("right")
            expected = sum(1 for value in values
                           if (left <= value < right) or
                           (right == edges[-1] and left <= value <= right))
            add(f"histogram {record['group']} bin {record['bin']}", record.get("count"), expected)
            add(f"histogram {record['group']} bin {record['bin']} left", left, edges[record["bin"]])
            add(f"histogram {record['group']} bin {record['bin']} right", right,
                edges[record["bin"] + 1])

    elif chart_type == "line_series":
        import matplotlib.dates as mdates
        vectors = {}
        for row in rows:
            try:
                y = float(row.get(y_col))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(y):
                continue
            if stats.get("x_is_datetime"):
                epoch = vizkit.parse_datetime(row.get(x_col))
                if epoch is None:
                    continue
                x = mdates.date2num(_dt.datetime.fromtimestamp(epoch, _dt.timezone.utc))
            else:
                try:
                    x = float(row.get(x_col))
                except (TypeError, ValueError):
                    continue
            group = plotting._display_group(plotting._group_key(row.get(group_col))) \
                if group_col else None
            vectors.setdefault((group, x), []).append(y)
        for record in stats.get("trend_records") or []:
            values = vectors.get((record.get("group"), record.get("x")), [])
            add(f"line {record.get('group')} x={record.get('x')} n", record.get("n"), len(values))
            add(f"line {record.get('group')} x={record.get('x')} mean", record.get("mean_y"),
                statistics.mean(values) if values else None)
        add("line raw n", stats.get("n_points"), sum(len(v) for v in vectors.values()))

    elif chart_type == "stacked_bar":
        raw, seen, counts = {}, {}, {}
        for row in rows:
            category = str(row.get(x_col)) if row.get(x_col) is not None else None
            component_col = group_col or fig_spec.get("component_col")
            component = str(row.get(component_col)) if component_col and row.get(component_col) is not None else None
            try:
                value = float(row.get(y_col))
            except (TypeError, ValueError):
                continue
            if category is None or not math.isfinite(value):
                continue
            raw.setdefault(category, {}).setdefault(component, 0.0)
            raw[category][component] += value
            seen.setdefault(category, {}).setdefault(component, True)
            counts[category] = counts.get(category, 0) + 1
        for record in stats.get("cell_states") or []:
            category = record["category"]
            component = None if record.get("is_missing") else record.get("source_component")
            display = record.get("component")
            expected_raw = (raw.get(category) or {}).get(component, 0.0)
            add(f"stack {category}/{display} raw", record.get("raw_sum"), expected_raw)
            expected_state = ("unobserved" if component not in (seen.get(category) or {}) else
                              "true_zero" if expected_raw == 0 else "observed")
            flag(f"stack {category}/{display} state", record.get("state"), expected_state)
            total = sum((raw.get(category) or {}).values())
            expected_plot = (expected_raw / total if stats.get("normalized") and total > 0 else
                             None if stats.get("normalized") else expected_raw)
            add(f"stack {category}/{display} plotted", record.get("plotted_value"), expected_plot)
        for category, expected_n in counts.items():
            add(f"stack {category} n", (stats.get("n_per_category") or {}).get(category), expected_n)

    elif chart_type == "category_count":
        expected = {}
        missing = 0
        for row in rows:
            value = row.get(x_col)
            if value is None:
                missing += 1
            else:
                key = str(value)
                expected[key] = expected.get(key, 0) + 1
        for category, count in (stats.get("counts") or {}).items():
            add(f"count {category}", count, expected.get(category, 0))
        add("count total", stats.get("n_total"), sum(expected.values()))
        add("count missing", stats.get("missing_excluded"), missing)
    else:
        flag("supported independent chart audit", False)

    return {"checks": checks, "check_count": len(checks), "independent": True,
            "all_match": bool(checks) and all(check["match"] for check in checks),
            "method": "stdlib arithmetic; independent adaptive-integration t quantiles; complete chart-family coverage",
            "tolerance": "relative 1e-10; independent t-based intervals 2e-7"}


def _outlier_report(clean_rows, lineage, columns, col_types, max_listed=50):
    """Flag, but never remove, improbable values in every numeric column.

    Two documented rules are applied to the cleaned values: Tukey fences at
    1.5 x IQR and a robust z-score |x - median| / (1.4826 x MAD) > 3.5.  Rows
    refer to original source indices so a reader can inspect the raw record.
    """
    report = {}
    for col in columns:
        if col_types.get(col) not in ("continuous", "integer", "numeric"):
            continue
        values, indices = [], []
        for position, row in enumerate(clean_rows):
            try:
                value = float(row.get(col))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values.append(value)
                source = lineage[position].get("row_index", position) if position < len(lineage) else position
                indices.append(int(source))
        if len(values) < 4:
            report[col] = {"n": len(values), "tukey_outliers": 0, "robust_z_outliers": 0,
                           "rows": [], "reason": "fewer than 4 values; outlier screening not applied"}
            continue
        array = np.asarray(values, dtype=float)
        q1, q3 = (float(v) for v in np.percentile(array, [25, 75], method="linear"))
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        median = float(np.median(array))
        mad = float(np.median(np.abs(array - median))) * 1.4826
        flagged = {}
        for value, source in zip(values, indices):
            reasons = []
            if value < low or value > high:
                reasons.append("outside Tukey 1.5*IQR fences")
            if mad > 0 and abs(value - median) / mad > 3.5:
                reasons.append("robust z > 3.5")
            if reasons:
                flagged[source] = {"row_index": source, "value": value, "rules": reasons}
        ordered = sorted(flagged.values(), key=lambda item: -abs(item["value"] - median))
        entry = {"n": len(values), "q1": q1, "q3": q3, "fences": [low, high],
                 "median": median, "mad_scaled": mad,
                 "tukey_outliers": sum(1 for item in ordered if item["rules"][0].startswith("outside")),
                 "robust_z_outliers": sum(1 for item in ordered if "robust z > 3.5" in item["rules"]),
                 "n_flagged": len(ordered), "rows": ordered[:max_listed],
                 "action": "reported only; values retained unless the case requests removal"}
        if len(ordered) > max_listed:
            entry["rows_truncated"] = True
        if mad == 0:
            entry["robust_z_note"] = "MAD is zero; robust z rule not applicable"
        report[col] = entry
    return report


def _markdown_cell(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(_markdown_cell(v) for v in value[:8]) + (" …" if len(value) > 8 else "")
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(" --- " for _ in headers) + "|"]
    lines.extend("| " + " | ".join(_markdown_cell(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def _write_data_dictionary(out_dir, columns, dictionary, col_types, quality, clean_rows):
    rows = []
    for col in columns:
        meta = dictionary.get(col, {})
        missing = (quality.get("missing_by_column") or {}).get(col, 0)
        numeric_values = []
        if col_types.get(col) in ("continuous", "integer", "numeric"):
            for row in clean_rows:
                try:
                    value = float(row.get(col))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    numeric_values.append(value)
        outliers = (quality.get("outlier_report") or {}).get(col) or {}
        if numeric_values:
            array = np.asarray(numeric_values)
            summary = (f"mean {float(array.mean()):.6g}; SD {float(array.std(ddof=1)) if len(array) > 1 else float('nan'):.6g}; "
                       f"range {float(array.min()):.6g}–{float(array.max()):.6g}"
                       + (f"; {outliers['n_flagged']} outlier-flagged" if outliers.get("n_flagged") else ""))
        else:
            categories = []
            for row in clean_rows:
                value = row.get(col)
                if value is not None and str(value) not in categories:
                    categories.append(str(value))
            summary = (f"{len(categories)} distinct categories"
                       + (": " + ", ".join(categories[:6]) if categories else "") +
                       (" …" if len(categories) > 6 else ""))
        rows.append([col, meta.get("label") or col, col_types.get(col) or "unspecified",
                     meta.get("unit") or "—", len(numeric_values) if numeric_values else
                     sum(1 for row in clean_rows if row.get(col) is not None),
                     missing, summary])
    text = ["# 数据字典 / Data dictionary", "",
            "Types and units follow the case dictionary; counts refer to the cleaned table "
            "(`cleaned_data.tsv`). Outlier flags are reported in `data_quality.json` and never "
            "remove values silently.", "",
            _markdown_table(["column", "label", "type", "unit", "n valid", "missing", "summary"], rows), ""]
    path = os.path.join(out_dir, "data_dictionary.md")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(text))
    return path


def _write_report(out_dir, result, case, columns, dictionary, col_types, quality,
                  clean_rows, figure_specs, replay_command):
    """Human-readable case report linking every figure to its evidence files."""
    overall = result["status"]["overall"] if isinstance(result.get("status"), dict) else result.get("status")
    figures = result.get("figures") or []
    lines = [f"# {case.title or case.case_id} — 图件报告 / Figure report", "",
             f"- case_id: `{case.case_id}`", f"- Overall status: **{overall}**",
             f"- Figures: {sum(1 for f in figures if f.get('status') == 'complete')}/{len(figures)} complete",
             f"- Generated: {result.get('generated_at')}", "",
             "## 1. 数据与清洗 / Data and cleaning", ""]
    missing = {c: n for c, n in (quality.get("missing_by_column") or {}).items() if n}
    cleaning_rows = [
        ["rows", quality.get("n_original"), quality.get("n_kept")],
        ["duplicate rows", quality.get("duplicates_kept_and_reported", 0) +
         quality.get("n_duplicates_removed", 0),
         "removed" if quality.get("drop_duplicates") else "kept and reported"],
        ["missing cells", sum(missing.values()), ", ".join(f"{c}: {n}" for c, n in missing.items()) or "none"],
        ["declared missing markers", sum((quality.get("declared_missing_by_column") or {}).values()),
         ", ".join(f"{c}: {n}" for c, n in (quality.get("declared_missing_by_column") or {}).items()) or "none"],
        ["sentinel values", sum((quality.get("sentinel_by_column") or {}).values()),
         ", ".join(f"{c}: {n}" for c, n in (quality.get("sentinel_by_column") or {}).items()) or "none"],
    ]
    lines += [_markdown_table(["check", "count", "detail"], cleaning_rows), "",
              "Cleaned table: `cleaned_data.tsv`; every change with its source row: `data_quality.json`.", ""]
    flagged = {c: entry for c, entry in (quality.get("outlier_report") or {}).items() if entry.get("n_flagged")}
    if flagged:
        lines += ["### 异常值 / Outlier flags (reported, retained)", "",
                  _markdown_table(["column", "n flagged", "Tukey 1.5×IQR", "robust z > 3.5", "rows (value)"],
                                  [[c, e["n_flagged"], e["tukey_outliers"], e["robust_z_outliers"],
                                    ", ".join(f"{r['row_index']} ({r['value']:.6g})" for r in e["rows"][:8]) +
                                    (" …" if len(e["rows"]) > 8 else "")] for c, e in flagged.items()]), ""]
    else:
        lines += ["Outlier screening (Tukey 1.5×IQR and robust z > 3.5) flagged no values.", ""]
    lines += ["## 2. 数据字典 / Data dictionary", "",
              "See `data_dictionary.md` for every column's label, type, unit, valid n and summary.", ""]
    lines += ["## 3. 图件 / Figures", ""]
    for figure in figures:
        fid = figure.get("figure_id")
        lines += [f"### {fid} — {figure.get('chart_type') or 'not rendered'} — {figure.get('status')}", ""]
        if figure.get("status") == "error":
            lines += [f"Error: {figure.get('error')}", ""]
            continue
        png = (figure.get("files") or {}).get("png", {}).get("path")
        if png:
            lines += [f"![{fid}]({os.path.basename(png)})", ""]
        lines += [(figure.get("caption") or "").strip(), ""]
        spec = figure_specs.get(fid) or {}
        stat_rows = _statistics_rows(spec, figure.get("analysis") or {})
        if stat_rows:
            shown = stat_rows[:12]
            headers = []
            for key in dict.fromkeys(key for row in shown for key in row):
                values = [row.get(key) for row in shown]
                if all(value is None for value in values):
                    continue
                if any(key != other and values == [row.get(other) for row in shown]
                       for other in headers):
                    continue  # identical duplicate column (e.g. display label)
                headers.append(key)
            lines += [_markdown_table(headers, [[row.get(h) for h in headers] for row in shown]), ""]
            if len(stat_rows) > 12:
                lines += [f"Showing 12 of {len(stat_rows)} rows; complete table: "
                          f"`{figure.get('data_files', {}).get('statistics_tsv')}`.", ""]
        significance = (figure.get("analysis") or {}).get("significance")
        if significance:
            info = significance.get("result") if isinstance(significance, dict) else None
            if isinstance(info, dict) and info.get("method") not in (None, "not computed"):
                pairs = info.get("pairs") or []
                lines += ["Significance: " + str(info.get("method")) + ". " +
                          "; ".join(f"{p.get('a')} vs {p.get('b')}: p={_markdown_cell(p.get('p'))}"
                                    f", adjusted p={_markdown_cell(p.get('p_adjusted'))}"
                                    f" → {p.get('label') or 'not tested'}" for p in pairs[:8]), ""]
            elif isinstance(info, dict):
                lines += ["Significance not computed: " + str(info.get("reason")), ""]
        if figure.get("warnings"):
            lines += ["Warnings: " + "; ".join(figure["warnings"]), ""]
        files = figure.get("files") or {}
        lines += ["Files: " + ", ".join(f"[{fmt}]({os.path.basename(files[fmt]['path'])})"
                                        for fmt in ("pdf", "png", "svg") if files.get(fmt, {}).get("path")), ""]
    lines += ["## 4. 统计方法 / Statistical methods", "",
              "Definitions (SD with n−1, SEM, t-based 95% CI, Pearson r, OLS mean-confidence bands, "
              "Welch / ANOVA / Kruskal–Wallis with Holm-adjusted pairwise tests) are documented in the "
              "Skill's `references/statistical_methods.md`; the exact values for each figure are in its "
              "`*_statistics.tsv`.", "",
              "## 5. 不确定性与限制 / Uncertainty and limits", ""]
    uncertainty = [u for u in (result.get("uncertainty") or []) if u]
    lines += [f"- {u}" for u in uncertainty] or ["- None recorded."]
    lines += ["", "## 6. 复现与核验 / Reproduction and verification", "",
              f"- Code version: {result.get('evidence_map', {}).get('code_version')}; "
              f"Python {result.get('evidence_map', {}).get('python')}, "
              f"NumPy {result.get('evidence_map', {}).get('numpy')}, "
              f"Matplotlib {result.get('evidence_map', {}).get('dependencies', {}).get('matplotlib')}",
              f"- From this directory: `{replay_command}`",
              "- All delivered files with byte counts and SHA-256: `artifact_manifest.json`",
              "- Independent numerical checks per figure: `result.json` → `figures[].qa.numerical`", ""]
    path = os.path.join(out_dir, "report.md")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    return path


def _write_contact_sheet(thumbnails, figure_ids, path, dpi=200):
    """Vertical raster overview with a common thumbnail width; vector pages are in all_figures.pdf."""
    label_px = 18
    canvas_w = max(thumb.shape[1] for thumb in thumbnails)
    total_h = sum(thumb.shape[0] for thumb in thumbnails) + label_px * len(thumbnails)
    fig = plt.figure(figsize=(canvas_w / dpi, total_h / dpi), dpi=dpi)
    top = total_h
    for thumb, fid in zip(thumbnails, figure_ids):
        top -= label_px
        fig.text(0.004, (top + 2) / total_h, f"Figure {fid}", ha="left", va="bottom",
                 fontsize=8, color="#111111")
        thumb_h, thumb_w = thumb.shape[:2]
        top -= thumb_h
        ax = fig.add_axes([(canvas_w - thumb_w) / 2 / canvas_w, top / total_h,
                           thumb_w / canvas_w, thumb_h / total_h])
        ax.imshow(thumb, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(case_path: str, task_path: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    started = _now_utc()

    # ---- 0. Freeze input and contract --------------------------------
    raw_case = vizkit.load_json_or_none(case_path)
    if raw_case is None:
        result = _failure_result(case_path, "case.json not found or not valid JSON")
        _write_result(out_dir, result)
        return result

    case = Case(raw_case, case_path)
    code_evidence = _snapshot_code(out_dir)
    case_snapshot_path = os.path.join(out_dir, "case_snapshot.json")
    with open(case_snapshot_path, "w", encoding="utf-8") as f:
        f.write(json_dumps(raw_case))
    case_hash = sha256_file(case_snapshot_path)

    task_text = ""
    if task_path and os.path.isfile(task_path):
        with open(task_path, "r", encoding="utf-8", errors="replace") as f:
            task_text = f.read()

    # ---- 1. Resolve and load dataset ---------------------------------
    ds = load_dataset(case.dataset_spec, case.case_dir, case_path)
    columns = ds.get("columns", [])
    rows = ds.get("rows", [])
    if ds.get("error"):
        result = _failure_result(case_path, f"dataset load failed: {ds['error']}",
                                 case_id=case.case_id, sources=ds)
        _bind_output_contract(result, case.output_contract)
        _write_result(out_dir, result)
        return result

    # ---- 2. Data dictionary and types --------------------------------
    dictionary = {}
    for col in columns:
        dictionary.setdefault(col, {"column": col, "label": col})
    dict_norm = _first(case.raw, "dictionary", "data_dictionary", "fields",
                       "columns", "schema")
    if isinstance(dict_norm, dict):
        for k, v in dict_norm.items():
            if isinstance(v, dict):
                merged = dict(v)
                merged.setdefault("column", k)
                merged.setdefault("label", v.get("label") or k)
                dictionary[k] = merged
            else:
                dictionary[k] = {"column": k, "label": str(v)}
    elif isinstance(dict_norm, list):
        for e in dict_norm:
            if isinstance(e, dict):
                name = _first(e, "column", "name", "field", "variable", "key")
                if name:
                    merged = dict(e)
                    merged.setdefault("column", name)
                    merged.setdefault("label", e.get("label") or str(name))
                    dictionary[str(name)] = merged
    # Also merge a dictionary nested under dataset.
    if isinstance(case.dataset_spec, dict):
        inner = _first(case.dataset_spec, "dictionary", "fields", "columns", "schema")
        if isinstance(inner, list):
            for e in inner:
                if isinstance(e, dict):
                    name = _first(e, "column", "name", "field", "variable", "key")
                    if name and str(name) in dictionary:
                        dictionary[str(name)] = {**dictionary[str(name)], **e}

    col_types = infer_types(columns, rows, dictionary)
    plan = analysis_plan.compile_analysis_plan(case.raw, task_text, columns,
                                               dictionary, col_types)
    plan_path = os.path.join(out_dir, "analysis_plan.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        f.write(json_dumps(plan))

    # ---- 3. Clean data -------------------------------------------------
    drop_dup = False
    if isinstance(case.dataset_spec, dict):
        drop_dup = bool(case.dataset_spec.get("drop_duplicates")) or \
            bool(case.raw.get("drop_duplicates"))
    cleaned = clean_dataset(columns, rows, dictionary, drop_duplicates=drop_dup)
    clean_rows = cleaned["rows"]
    clean_lineage = [{"plotted_row_index": i,
                      "source_row_indices": [entry["row_index"]],
                      "transform": "cleaning only"}
                     for i, entry in enumerate(cleaned.get("lineage", []))]
    quality = cleaned["quality"]
    quality["outlier_report"] = _outlier_report(clean_rows, cleaned.get("lineage", []),
                                                columns, col_types)

    cleaned_tsv = os.path.join(out_dir, "cleaned_data.tsv")
    write_tsv(cleaned_tsv, columns, clean_rows)
    quality_path = os.path.join(out_dir, "data_quality.json")
    source_tsv = os.path.join(out_dir, "source_data.tsv")
    write_tsv(source_tsv, columns, rows)
    replay_case_path, replay_task_path = _write_replay_inputs(
        out_dir, raw_case, plan, dictionary, task_text)

    # Font resolution covers labels, explicit request text and category values;
    # checking only dictionary labels misses Chinese titles and group names.
    all_label_text = " ".join(
        [str(dictionary.get(c, {}).get("label", c)) for c in columns] +
        [json.dumps(plan["requests"], ensure_ascii=False),
         json.dumps(rows, ensure_ascii=False, default=str)]
    )
    font_family, font_note = resolve_font(all_label_text)
    if font_note:
        quality.setdefault("notes", []).append(font_note)
    apply_theme(font_family or "DejaVu Sans")

    # ---- 4. Route + render each figure --------------------------------
    figure_results = []
    figure_specs = {}
    seen_render_ids = set()
    # One vector document holding every rendered figure, plus a raster overview.
    collection_pdf = os.path.join(out_dir, "all_figures.pdf")
    collection_pages = None
    collection_ids, collection_thumbs = [], []
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        collection_pages = PdfPages(collection_pdf, metadata={
            "Title": f"{case.case_id} figures", "Creator": "research-data-visualization",
            "CreationDate": _dt.datetime(1970, 1, 1), "ModDate": _dt.datetime(1970, 1, 1)})
    except Exception as exc:  # noqa: BLE001 - the per-figure exports remain authoritative
        collection_error = f"{type(exc).__name__}: {exc}"
        collection_pages = None
    else:
        collection_error = None
    unmet = list(plan.get("issues") or [])
    for req_raw in plan["requests"]:
        fig_id = str(req_raw.get("figure_id") or req_raw.get("id")
                     or f"F{len(figure_results)+1}") if isinstance(req_raw, dict) \
            else f"F{len(figure_results)+1}"
        fig = None
        try:
            if not isinstance(req_raw, dict):
                raise ValueError("figure request must be a JSON object")
            if fig_id in seen_render_ids:
                raise ValueError(f"duplicate figure_id refused: {fig_id}")
            seen_render_ids.add(fig_id)
            req = plotting.canonicalize_request(req_raw)
            routing = plotting.route_chart(req, col_types)
            fig_spec = build_fig_spec(req, columns, clean_rows, dictionary, col_types,
                                      routing, font_family or "DejaVu Sans",
                                      row_lineage=clean_lineage)
            fig_spec["figure_id"] = fig_id
            figure_specs[fig_id] = fig_spec
            if not fig_spec["x_col"] and not fig_spec["variables"] and \
                    fig_spec["chart_type"] not in ("correlation_heatmap",):
                raise ValueError("could not determine x/y columns")

            fig, analysis = plotting.build_figure(fig_spec)
            if fig is None:
                raise ValueError(analysis.get("error", "no figure"))
            measured_visual_qa = visual_qa.solve_layout(fig, fig_spec)
            analysis["visual_qa"] = measured_visual_qa
            analysis.setdefault("layout_adjustment", []).extend(
                measured_visual_qa.get("layout_adjustments") or [])

            # Export the exact data used by the renderer, not an unrelated raw
            # or pre-aggregation table.  Always retain the three publication
            # formats, while reporting any additionally requested unsupported one.
            _write_figure_data(out_dir, fig_id, fig_spec, analysis)
            out_base = os.path.join(out_dir, f"figure_{fig_id}")
            supported = {"pdf", "png", "svg"}
            format_gaps = [f for f in fig_spec["formats"] if f not in supported]
            export_formats = sorted(set(fig_spec["formats"]) & supported | supported)
            saved = vizkit.save_figure(fig, out_base, dpi=fig_spec["dpi"],
                                       formats=export_formats)
            if collection_pages is not None:
                collection_pages.savefig(fig)
                try:
                    original_dpi = fig.get_dpi()
                    # Render every thumbnail at the pixel width of a double-column canvas.
                    width_mm = fig.get_size_inches()[0] * vizkit.MM_PER_INCH
                    fig.set_dpi(max(200, int(round(200 * vizkit.DOUBLE_COLUMN_MM / width_mm))))
                    fig.canvas.draw()
                    collection_thumbs.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
                    fig.set_dpi(original_dpi)
                    collection_ids.append(fig_id)
                except Exception as exc:  # noqa: BLE001
                    collection_error = collection_error or f"preview: {type(exc).__name__}: {exc}"
            plt.close(fig)
            fig = None

            concrete_type = analysis.get("chart_family") or fig_spec["chart_type"]
            files_qa = file_checks(saved)
            numeric_qa = numerical_recheck(analysis, concrete_type, fig_spec)
            warnings = []
            figure_text = json.dumps(req, ensure_ascii=False) + " " + " ".join(
                str(dictionary.get(c, {}).get("label", c)) for c in columns)
            if font_note and needs_cjk(figure_text):
                warnings.append(font_note)
            missing_formats = [f for f in sorted(supported) if f not in saved]
            failed_files = [f for f, check in files_qa.items()
                            if not check.get("exists") or check.get("non_blank") is False]
            if numeric_qa.get("all_match") is not True:
                warnings.append("independent numerical recheck is incomplete or found a mismatch")
            if not measured_visual_qa.get("ok"):
                warnings.append(
                    f"visual QA failed: clipped={measured_visual_qa.get('clipped_text_count')}, "
                    f"overlaps={measured_visual_qa.get('text_overlap_count')}, "
                    f"missing_glyphs={measured_visual_qa.get('glyphs', {}).get('missing_glyph_count')}, "
                    f"small_fonts={measured_visual_qa.get('below_minimum_font_count')}, "
                    f"color_ok={measured_visual_qa.get('color', {}).get('ok')}")
            if fig_spec.get("significance"):
                significance_analysis = analysis.get("significance")
                if not significance_analysis:
                    warnings.append("requested significance was not computable for the supplied groups")
                elif not significance_analysis.get("provided") and \
                        (significance_analysis.get("result") or {}).get("method") == "not computed":
                    warnings.append("requested significance declined: " +
                                    str((significance_analysis.get("result") or {}).get("reason")))
            repro_cmd = ["python", "-B", "code/pipeline.py",
                         "--case", "replay_case.json"]
            if replay_task_path:
                repro_cmd += ["--task", "task_snapshot.md"]
            repro_cmd += ["--out", "."]
            qa = {
                "files": files_qa,
                "numerical": numeric_qa,
                "visual": measured_visual_qa,
                "missing_required_formats": missing_formats,
                "failed_files": failed_files,
                "warnings": warnings,
                "repro": {
                    "cleaned_tsv_sha256": sha256_file(cleaned_tsv),
                    "spec_sha256": sha256_text(json_dumps(fig_spec)),
                    "repro_command": shlex.join(repro_cmd),
                },
            }
            figure_status = ("complete" if not (format_gaps or missing_formats or
                                                failed_files or warnings)
                             else "partial")
            figure_results.append({
                "figure_id": fig_id,
                "status": figure_status,
                "chart_type": concrete_type,
                "routing": routing,
                "title": fig_spec.get("title"),
                "panel": fig_spec.get("panel"),
                "caption": analysis.get("caption", ""),
                "analysis": analysis,
                "chart_elements": _chart_elements(fig_spec, analysis, saved),
                "layout_adjustment": analysis.get("layout_adjustment", []),
                "format_gaps": format_gaps,
                "warnings": warnings,
                "files": saved,
                "data_files": {
                    "figure_tsv": f"figure_{fig_id}.tsv",
                    "spec_json": f"figure_{fig_id}_spec.json",
                    "analysis_json": f"figure_{fig_id}_analysis.json",
                    "lineage_json": f"figure_{fig_id}_lineage.json",
                    "statistics_tsv": f"figure_{fig_id}_statistics.tsv",
                },
                "qa": qa,
            })
        except Exception as exc:  # noqa: BLE001 - isolate every figure failure
            if fig is not None:
                plt.close(fig)
            figure_results.append(_figure_error(req_raw, f"{type(exc).__name__}: {exc}",
                                                traceback.format_exc(), figure_id=fig_id))

    if not plan["requests"]:
        unmet.append("no figure request could be compiled from case.json/task.md; no figures produced")

    # ---- 5. Data-to-visual map ----------------------------------------
    data_to_visual = _build_data_to_visual_map(figure_results, figure_specs)

    # ---- 6. Baseline comparison (deterministic defence table) ---------
    baseline = _baseline_comparison()

    # ---- 7. Assemble result.json --------------------------------------
    _apply_file_qa(figure_results, out_dir)
    figure_collection = {"pdf": None, "preview_png": None, "pages": collection_ids,
                         "note": None}
    if collection_pages is not None:
        try:
            collection_pages.close()
        except Exception as exc:  # noqa: BLE001
            collection_error = collection_error or f"pdf close: {type(exc).__name__}: {exc}"
        if collection_ids and os.path.isfile(collection_pdf):
            figure_collection["pdf"] = {"path": collection_pdf, "bytes": os.path.getsize(collection_pdf),
                                        "sha256": sha256_file(collection_pdf), "pages": len(collection_ids)}
        else:
            figure_collection["pdf"] = None
            if os.path.isfile(collection_pdf):
                try:
                    os.remove(collection_pdf)
                except OSError:
                    pass
    if collection_thumbs:
        preview_path = os.path.join(out_dir, "all_figures.png")
        try:
            _write_contact_sheet(collection_thumbs, collection_ids, preview_path)
            figure_collection["preview_png"] = {"path": preview_path,
                                               "bytes": os.path.getsize(preview_path),
                                               "sha256": sha256_file(preview_path)}
        except Exception as exc:  # noqa: BLE001
            collection_error = collection_error or f"preview: {type(exc).__name__}: {exc}"
    figure_collection["note"] = collection_error or (
        "One vector page per rendered figure, in request order; per-figure files remain authoritative.")
    overall = _overall_status(figure_results)
    overall["unmet"] = list(unmet)
    if unmet and overall["overall"] == "complete":
        overall["overall"] = "partial"
    summary = _build_summary(figure_results, quality)
    # Write quality only after font and rendering notes have been added so the
    # standalone file and result.json describe the same run.
    with open(quality_path, "w", encoding="utf-8") as f:
        f.write(json_dumps(quality))

    result = {
        "case_id": case.case_id,
        "title": case.title,
        "status": overall,
        "summary": summary,
        "figures": figure_results,
        "data_to_visual_map": data_to_visual,
        "baseline_comparison": baseline,
        "data_quality": quality,
        "analysis_plan": plan,
        "evidence_map": {
            "case_input": {"path": case_path, "sha256": sha256_file(case_path)},
            "task_input": ({"path": task_path, "sha256": sha256_file(task_path)}
                           if task_path and os.path.isfile(task_path) else None),
            "case_snapshot": {"path": "case_snapshot.json", "sha256": case_hash},
            "analysis_plan": {"path": "analysis_plan.json", "sha256": sha256_file(plan_path)},
            "dataset_input": ({"path": ds.get("resolved_path"),
                               "sha256": ds.get("source_sha256"),
                               "bytes": ds.get("source_bytes")}
                              if ds.get("resolved_path") else None),
            "source_data": {"path": "source_data.tsv", "sha256": sha256_file(source_tsv)},
            "replay_case": {"path": "replay_case.json", "sha256": sha256_file(replay_case_path)},
            "task_snapshot": ({"path": "task_snapshot.md", "sha256": sha256_file(replay_task_path)}
                              if replay_task_path else None),
            "cleaned_data": {"path": "cleaned_data.tsv", "sha256": sha256_file(cleaned_tsv)},
            "data_quality": {"path": "data_quality.json", "sha256": sha256_file(quality_path)},
            "code_version": CODE_VERSION,
            "code": code_evidence,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "dependencies": {"numpy": np.__version__, "matplotlib": _mpl_version()},
            "run_plan": {
                "started_at": started,
                "command": shlex.join(
                    ["python", "-B", "code/pipeline.py",
                     "--case", "replay_case.json"] +
                    (["--task", "task_snapshot.md"] if replay_task_path else []) +
                    ["--out", "."]),
                "working_directory": "output directory",
            },
        },
        "figure_collection": figure_collection,
        "uncertainty": _uncertainty(figure_results, font_note),
        "change_records": [{"at": started, "action": "pipeline run", "detail":
                            f"case={case.case_id} figures={len(figure_results)}"}],
        "sources": {
            "case_path": case_path,
            "task_path": task_path or None,
            "dataset_origin": ds.get("origin"),
            "resolved_dataset_path": ds.get("resolved_path"),
            "source_row_index_base": 0,
            "table": ds.get("table"),
            "query": ds.get("query"),
            "replay_query": (case.dataset_spec.get("replay_query")
                             if isinstance(case.dataset_spec, dict) else None),
            "replay_table": (case.dataset_spec.get("replay_table")
                             if isinstance(case.dataset_spec, dict) else None),
            "replay_origin": (case.dataset_spec.get("replay_origin")
                              if isinstance(case.dataset_spec, dict) else None),
            "tried_paths": ds.get("tried_paths"),
        },
        "generated_at": started,
    }

    # Aliases so common output-contract field names resolve literally, not
    # merely via the binding map.  Kept in sync with the canonical keys above.
    result["statistics"] = {
        f.get("figure_id"): (f.get("analysis") or {}).get("stats", {})
        for f in figure_results if f.get("status") in ("complete", "partial")}
    result["evidence"] = result["evidence_map"]
    result["results"] = figure_results
    result["anomalies"] = (
        [{"kind": "value_cleaning", **x} for x in quality.get("value_changes", [])] +
        [{"kind": "duplicate", **x} for x in quality.get("duplicate_rows", [])] +
        [{"kind": "runtime", "detail": u} for u in result.get("uncertainty", []) if u]
    )

    result["captions"] = {"path": "captions.md"}
    result["report"] = {"path": "report.md"}
    result["data_dictionary"] = {"path": "data_dictionary.md"}
    result["evidence_map"]["artifact_manifest"] = {"path": "artifact_manifest.json"}
    if figure_collection.get("pdf"):
        result["evidence_map"]["figure_collection"] = {
            "path": "all_figures.pdf", "sha256": figure_collection["pdf"]["sha256"]}
    _bind_output_contract(result, case.output_contract)
    captions_path = _write_captions(out_dir, result)
    result["captions"]["sha256"] = sha256_file(captions_path)
    result["evidence_map"]["captions"] = result["captions"]
    dictionary_path = _write_data_dictionary(out_dir, columns, dictionary, col_types,
                                              quality, clean_rows)
    result["data_dictionary"]["sha256"] = sha256_file(dictionary_path)
    result["evidence_map"]["data_dictionary"] = result["data_dictionary"]
    report_path = _write_report(out_dir, result, case, columns, dictionary, col_types,
                                quality, clean_rows, figure_specs,
                                result["evidence_map"]["run_plan"]["command"])
    result["report"]["sha256"] = sha256_file(report_path)
    result["evidence_map"]["report"] = result["report"]
    _write_result(out_dir, result)
    _write_artifact_manifest(out_dir)
    return result


def _mpl_version() -> str:
    try:
        import matplotlib
        return matplotlib.__version__
    except Exception:
        return "unknown"


def _write_figure_data(out_dir, fig_id, fig_spec, analysis):
    """Persist the exact renderer input and its original-row lineage."""
    base = os.path.join(out_dir, f"figure_{fig_id}")
    rows = fig_spec.get("data", [])
    columns = fig_spec.get("columns", [])
    subset_cols = [c for c in (fig_spec.get("variables") or []) if c]
    if not subset_cols:
        subset_cols = [c for c in [fig_spec.get("x_col"), fig_spec.get("y_col"),
                                   fig_spec.get("group_col"),
                                   fig_spec.get("component_col"),
                                   (fig_spec.get("replicate_aggregation") or {}).get("unit_col")]
                       if c]
    subset_cols = list(dict.fromkeys(c for c in subset_cols if c in columns)) or columns
    write_tsv(f"{base}.tsv", subset_cols, rows)
    with open(f"{base}_spec.json", "w", encoding="utf-8") as f:
        f.write(json_dumps(fig_spec))
    with open(f"{base}_analysis.json", "w", encoding="utf-8") as f:
        f.write(json_dumps(analysis))
    lineage = fig_spec.get("row_lineage") or [
        {"plotted_row_index": i, "source_row_indices": [i], "transform": "unknown"}
        for i in range(len(rows))]
    with open(f"{base}_lineage.json", "w", encoding="utf-8") as f:
        f.write(json_dumps(lineage))
    stat_rows = _statistics_rows(fig_spec, analysis)
    if stat_rows:
        stat_columns = list(dict.fromkeys(key for row in stat_rows for key in row))
        write_tsv(f"{base}_statistics.tsv", stat_columns, stat_rows)


def _statistics_rows(fig_spec, analysis):
    stats = analysis.get("stats") or {}
    family = analysis.get("chart_family")
    if family in ("bar_with_error_points", "point_comparison", "boxplot_points"):
        fields = ("n", "mean", "sd", "se", "ci95", "q1", "median", "q3",
                  "whisker_low", "whisker_high", "outliers", "rule")
        return [{"group": key, **{field: value.get(field) for field in fields}}
                for key, value in stats.items() if isinstance(value, dict)]
    if family == "correlation_heatmap":
        return list(stats.get("records") or [])
    if family in ("scatter", "scatter_with_fit"):
        rows = []
        overall = stats.get("overall_pearson") or {}
        fit = stats.get("overall_fit") or {}
        rows.append({"scope": "overall", "group": "pooled",
                     "n": stats.get("n_complete_pairs"), "r": overall.get("r"),
                     "p": overall.get("p"), "slope": fit.get("slope"),
                     "intercept": fit.get("intercept"), "r2": fit.get("r2"),
                     "fit_drawn": stats.get("fit_scope") == "overall"})
        for record in stats.get("per_group") or []:
            corr, fit = record.get("pearson") or {}, record.get("fit") or {}
            rows.append({"scope": "group", "group": record.get("group"),
                         "n": record.get("n"), "r": corr.get("r"), "p": corr.get("p"),
                         "slope": fit.get("slope"), "intercept": fit.get("intercept"),
                         "r2": fit.get("r2"),
                         "fit_drawn": stats.get("fit_scope") == "group",
                         "band_defined": bool((record.get("confidence_band") or {}).get("lower"))})
        return rows
    if family == "histogram":
        return list(stats.get("hist_records") or [])
    if family == "line_series":
        return list(stats.get("trend_records") or [])
    if family == "stacked_bar":
        return list(stats.get("cell_states") or [])
    if family == "category_count":
        return [{"category": key, "count": value, "n_total": stats.get("n_total"),
                 "missing_excluded": stats.get("missing_excluded")}
                for key, value in (stats.get("counts") or {}).items()]
    return []


def _figure_error(req, message, tb=None, figure_id=None):
    fid = figure_id or (str(req.get("figure_id") or req.get("id") or "F")
                        if isinstance(req, dict) else "F")
    return {
        "figure_id": fid,
        "status": "error",
        "chart_type": None,
        "caption": "",
        "error": message,
        "traceback": tb,
        "files": {},
        "data_files": {},
        "chart_elements": {},
        "format_gaps": [],
        "qa": {"valid": False, "errors": [message]},
    }


def _apply_file_qa(figure_results, out_dir):
    """Run strict file/dimension/content checks before assigning overall status."""
    result_path = os.path.join(out_dir, "result.json")
    for figure in figure_results:
        if figure.get("status") == "error":
            continue
        qa = figure.setdefault("qa", {})
        qa_errors = list(qa.get("errors") or [])
        checks = figure_validation.check_figure_files(figure, result_path)
        for fmt, check in checks.items():
            qa.setdefault("files", {}).setdefault(fmt, {}).update(check)
            if not check.get("ok"):
                qa_errors.append(f"{fmt}: {check.get('reason', 'file QA failed')}")
        qa["errors"] = qa_errors
        qa["valid"] = (not qa_errors and qa.get("numerical", {}).get("all_match") is True and
                       qa.get("visual", {}).get("ok") is True)
        if qa_errors:
            figure["status"] = "partial"
            warnings = figure.setdefault("warnings", [])
            for error in qa_errors:
                if error not in warnings:
                    warnings.append(error)


def _overall_status(figure_results):
    n_complete = sum(1 for f in figure_results if f.get("status") == "complete")
    n_total = len(figure_results)
    if n_total == 0:
        overall = "partial"
    elif n_complete == n_total:
        overall = "complete"
    else:
        overall = "partial"
    return {"overall": overall, "figures_complete": n_complete,
            "figures_total": n_total, "unmet": [], "notes": []}


def _build_summary(figure_results, quality):
    n = len(figure_results)
    ok = sum(1 for f in figure_results if f.get("status") == "complete")
    charts = [f.get("chart_type") for f in figure_results if f.get("chart_type")]
    return (f"{ok}/{n} figures rendered ({', '.join(charts) if charts else 'none'}). "
            f"Cleaning: {quality.get('n_kept')}/{quality.get('n_original')} rows kept; "
            f"missing values reported per column; duplicates "
            f"{'removed' if quality.get('drop_duplicates') else 'kept and reported'}.")


def _build_data_to_visual_map(figure_results, figure_specs):
    """Ground every visual channel in the exact spec and exported figure rows."""
    out = []
    for f in figure_results:
        if f.get("status") not in ("complete", "partial"):
            continue
        spec = figure_specs.get(f["figure_id"], {})
        mapping = {}
        for field, channel in (("x_col", "position x"), ("y_col", "position y"),
                               ("group_col", "colour/shape"),
                               ("component_col", "stack/component")):
            value = spec.get(field)
            if value:
                mapping[str(value)] = channel
        for variable in spec.get("variables") or []:
            mapping[str(variable)] = "matrix row and column"
        if spec.get("wide_transform"):
            for variable in spec["wide_transform"].get("source_columns", []):
                mapping[str(variable)] = "wide value -> position y; column name -> position x"
        out.append({
            "figure_id": f["figure_id"],
            "chart_type": f["chart_type"],
            "mapping": mapping,
            "figure_data": f.get("data_files", {}).get("figure_tsv"),
            "lineage": f.get("data_files", {}).get("lineage_json"),
            "transform": (spec.get("wide_transform") or
                          ("mean within experimental unit" if spec.get("replicate_aggregation")
                           else "cleaning and complete-case filtering")),
            "error_bar": spec.get("error_bar"),
            "fit_by_group": spec.get("fit_group"),
        })
    return out


def _baseline_comparison():
    return [
        {"dimension": "chart selection",
         "common_failure": "pie/grouped-bar mismatches (angle for comparison, bars for time series)",
         "this_skill": "purpose+data-type routing table with recorded rejected alternatives",
         "evidence": "result.json[].routing"},
        {"dimension": "axis handling",
         "common_failure": "truncated baseline, log axis used as linear",
         "this_skill": "bars start at 0; scales explicit; ticks cover error bars",
         "evidence": "figure_N.png + spec"},
        {"dimension": "encoding readability",
         "common_failure": "colour-only coding that fails in grayscale/colour-blind print",
         "this_skill": "Okabe-Ito palette ordered by grayscale luminance; shape as second channel",
         "evidence": "scripts/vizkit.py"},
        {"dimension": "annotation and caption",
         "common_failure": "missing units, undefined error bars, no n",
         "this_skill": "labels carry units; error bars declared as SD/SEM/95% CI; captions give n and method",
         "evidence": "result.json[].caption"},
        {"dimension": "export spec",
         "common_failure": "low DPI, missing fonts, wrong column width",
         "this_skill": "PDF (embedded TrueType) + PNG >=300 dpi + editable SVG",
         "evidence": "figure_N.{pdf,png,svg}"},
        {"dimension": "reproducibility",
         "common_failure": "cleaning/stat decisions undocumented; rerun differs",
         "this_skill": "cleaned TSV + data_quality.json + spec + SHA-256 + repro command",
         "evidence": "result.json.evidence_map"},
        {"dimension": "failure handling",
         "common_failure": "silent data deletion or fabricated numbers",
         "this_skill": "missing/duplicate/sentinel rows reported; per-figure errors isolated",
         "evidence": "result.json.data_quality"},
    ]


def _uncertainty(figure_results, font_note):
    notes = []
    if font_note:
        notes.append(font_note)
    for f in figure_results:
        if f.get("status") == "error":
            notes.append(f"figure {f.get('figure_id')} failed: {f.get('error')}")
        elif f.get("status") == "partial":
            notes.append(f"figure {f.get('figure_id')} partial: " +
                         "; ".join(f.get("warnings") or f.get("format_gaps") or
                                   ["incomplete export or QA"]))
    return notes


def _failure_result(case_path, message, case_id="unknown", sources=None):
    return {"case_id": case_id,
            "status": {"overall": "error", "figures_complete": 0,
                       "figures_total": 0, "unmet": [message], "notes": []},
            "summary": message, "figures": [], "results": [],
            "data_to_visual_map": [],
            "uncertainty": [message],
            "change_records": [{"at": _now_utc(), "action": "pipeline failed",
                                "detail": message}],
            "sources": {"case_path": case_path, **(sources or {})},
            "evidence_map": {"case_path": case_path},
            "evidence": {"case_path": case_path}}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Deterministic research-figure pipeline")
    ap.add_argument("--case", required=True, help="path to case.json")
    ap.add_argument("--task", required=False, default=None, help="path to task.md")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args(argv)

    try:
        result = run_pipeline(args.case, args.task, args.out)
    except Exception as exc:  # noqa: BLE001 - always leave an honest result
        raw = vizkit.load_json_or_none(args.case) or {}
        case = Case(raw, args.case)
        result = _failure_result(args.case, f"unhandled {type(exc).__name__}: {exc}",
                                 case_id=case.case_id,
                                 sources={"traceback": traceback.format_exc()})
        _bind_output_contract(result, case.output_contract)
        _write_result(args.out, result)
    if not os.path.isfile(os.path.join(args.out, "result.json")):
        _write_result(args.out, result)
    print(json_dumps({"case_id": result.get("case_id"),
                      "status": _overall_of(result),
                      "figures": len(result.get("figures", [])),
                      "result": os.path.join(args.out, "result.json")}))
    return 0 if _overall_of(result) in ("complete", "partial") else 1


if __name__ == "__main__":
    raise SystemExit(main())
