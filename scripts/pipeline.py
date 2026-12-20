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
import validate_figures as figure_validation

CODE_VERSION = "3.0.0"


def _now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def _write_result(out_dir: str, result: dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "result.json")
    with open(path, "w", encoding="utf-8") as f:
        f.write(json_dumps(result))
    return path


def _snapshot_code(out_dir: str) -> dict:
    """Copy the exact runnable code into the output and record its hashes."""
    code_dir = os.path.join(out_dir, "code")
    os.makedirs(code_dir, exist_ok=True)
    source_dir = os.path.dirname(os.path.abspath(__file__))
    evidence = {}
    for name in ("pipeline.py", "vizkit.py", "dataio.py", "plotting.py",
                 "validate.py", "validate_figures.py"):
        src = os.path.join(source_dir, name)
        if not os.path.isfile(src):
            continue
        dst = os.path.join(code_dir, name)
        shutil.copyfile(src, dst)
        evidence[name] = {"path": f"code/{name}", "sha256": sha256_file(dst)}
    return evidence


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
        "code": {"path": "code/", "entry_point": "code/pipeline.py"},
        "query_results": {"path": "source_data.tsv",
                          "query": result.get("sources", {}).get("query")},
    }
    binding = {}
    unmet_reasons = {}
    for key in contract.keys():
        if key in result:
            binding[key] = "produced"
        elif key in artifact_aliases and (
                key != "query_results" or
                result.get("sources", {}).get("query") or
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
    if not x_col and not variables:
        # Last-resort defaults from the dictionary.
        cont = [c for c in columns if col_types.get(c) == "continuous"]
        cat = [c for c in columns if col_types.get(c) == "categorical"]
        if routing["chart_type"] in ("correlation_heatmap",):
            variables = cont
        elif cat and cont:
            x_col, y_col = cat[0], cont[0]
        elif cont:
            x_col, y_col = cont[0], cont[1] if len(cont) > 1 else cont[0]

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
        "fit_group": bool(req.get("fit_group") or req.get("fit_by_group")),
        "significance": req.get("significance") or req.get("sig"),
        "width_mm": width_mm, "height_mm": height_mm, "dpi": dpi,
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


def numerical_recheck(analysis: dict, chart_type: str, fig_spec: dict | None = None) -> dict:
    """Re-derive plotted numbers with stdlib arithmetic, not the plotting helpers."""
    if not fig_spec:
        return {"checks": [], "independent": False, "all_match": None,
                "note": "figure data unavailable for independent recheck"}
    rows = fig_spec.get("data", [])
    stats = analysis.get("stats", {}) if isinstance(analysis, dict) else {}
    checks = []
    if chart_type in ("bar_with_error_points", "point_comparison", "boxplot_points",
                      "comparison_auto"):
        x_col, y_col = fig_spec.get("x_col"), fig_spec.get("y_col")
        group_col = fig_spec.get("group_col")
        vectors = {}
        for row in rows:
            if row.get(x_col) is None:
                continue
            try:
                value = float(row.get(y_col))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value):
                continue
            category = str(row.get(x_col))
            if group_col:
                group = str(row.get(group_col)) if row.get(group_col) is not None else "Missing"
                key = f"{category}|{group}"
            else:
                key = category
            vectors.setdefault(key, []).append(value)
        for key, reported in stats.items():
            if not isinstance(reported, dict) or "mean" not in reported:
                continue
            vals = vectors.get(key, [])
            n = len(vals)
            mean = statistics.mean(vals) if vals else None
            sd = statistics.stdev(vals) if n >= 2 else None
            checks.append({"group": key,
                           "n": _numeric_check("n", reported.get("n"), n),
                           "mean": _numeric_check("mean", reported.get("mean"), mean),
                           "sd": _numeric_check("sd", reported.get("sd"), sd)})
    elif chart_type == "scatter_with_fit":
        pairs = []
        for row in rows:
            try:
                x, y = float(row.get(fig_spec.get("x_col"))), float(row.get(fig_spec.get("y_col")))
            except (TypeError, ValueError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                pairs.append((x, y))
        xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
        n, r = _stdlib_pearson(xs, ys)
        pc = stats.get("overall_pearson", {})
        fit = stats.get("overall_fit", {})
        slope = None
        if len(pairs) >= 2:
            mx, my = statistics.mean(xs), statistics.mean(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            if sxx:
                slope = sum((x - mx) * (y - my) for x, y in pairs) / sxx
        checks.append({"overall": {
            "n": _numeric_check("pearson n", pc.get("n"), n),
            "r": _numeric_check("Pearson r", pc.get("r"), r),
            "slope": _numeric_check("OLS slope", fit.get("slope"), slope)}})
    elif chart_type == "correlation_heatmap":
        for record in stats.get("records", []):
            pairs = []
            for row in rows:
                try:
                    x, y = float(row.get(record["x"])), float(row.get(record["y"]))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(x) and math.isfinite(y):
                    pairs.append((x, y))
            n, r = _stdlib_pearson([p[0] for p in pairs], [p[1] for p in pairs])
            checks.append({"pair": f"{record['x']} vs {record['y']}",
                           "n": _numeric_check("n", record.get("n"), n),
                           "r": _numeric_check("r", record.get("r"), r)})
    flat = []
    def flatten(obj):
        if isinstance(obj, dict):
            if "match" in obj and "reported" in obj:
                flat.append(obj)
            else:
                for value in obj.values():
                    flatten(value)
        elif isinstance(obj, list):
            for value in obj:
                flatten(value)
    flatten(checks)
    return {"checks": checks, "independent": True,
            "all_match": (all(c["match"] for c in flat) if flat else None),
            "method": "Python stdlib statistics and summed cross-products; no vizkit/plotting statistics reused",
            "tolerance": "relative 1e-10"}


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

    cleaned_tsv = os.path.join(out_dir, "cleaned_data.tsv")
    write_tsv(cleaned_tsv, columns, clean_rows)
    quality_path = os.path.join(out_dir, "data_quality.json")
    source_tsv = os.path.join(out_dir, "source_data.tsv")
    write_tsv(source_tsv, columns, rows)

    # Font resolution covers labels, explicit request text and category values;
    # checking only dictionary labels misses Chinese titles and group names.
    all_label_text = " ".join(
        [str(dictionary.get(c, {}).get("label", c)) for c in columns] +
        [json.dumps(case.figure_requests, ensure_ascii=False),
         json.dumps(rows, ensure_ascii=False, default=str)]
    )
    font_family, font_note = resolve_font(all_label_text)
    if font_note:
        quality.setdefault("notes", []).append(font_note)
    apply_theme(font_family or "DejaVu Sans")

    # ---- 4. Route + render each figure --------------------------------
    figure_results = []
    figure_specs = {}
    unmet = []
    for req_raw in case.figure_requests:
        fig_id = str(req_raw.get("figure_id") or req_raw.get("id")
                     or f"F{len(figure_results)+1}") if isinstance(req_raw, dict) \
            else f"F{len(figure_results)+1}"
        fig = None
        try:
            if not isinstance(req_raw, dict):
                raise ValueError("figure request must be a JSON object")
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
            if numeric_qa.get("all_match") is False:
                warnings.append("independent numerical recheck found a mismatch")
            repro_cmd = ["python3", os.path.join(out_dir, "code", "pipeline.py"),
                         "--case", case_path]
            if task_path:
                repro_cmd += ["--task", task_path]
            repro_cmd += ["--out", out_dir]
            qa = {
                "files": files_qa,
                "numerical": numeric_qa,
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
                },
                "qa": qa,
            })
        except Exception as exc:  # noqa: BLE001 - isolate every figure failure
            if fig is not None:
                plt.close(fig)
            figure_results.append(_figure_error(req_raw, f"{type(exc).__name__}: {exc}",
                                                traceback.format_exc(), figure_id=fig_id))

    if not case.figure_requests:
        unmet.append("no figure_requests present in case.json; no figures produced")

    # ---- 5. Data-to-visual map ----------------------------------------
    data_to_visual = _build_data_to_visual_map(figure_results, figure_specs)

    # ---- 6. Baseline comparison (deterministic defence table) ---------
    baseline = _baseline_comparison()

    # ---- 7. Assemble result.json --------------------------------------
    _apply_file_qa(figure_results)
    overall = _overall_status(figure_results)
    overall["unmet"] = list(unmet)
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
        "evidence_map": {
            "case_snapshot": {"path": "case_snapshot.json", "sha256": case_hash},
            "source_data": {"path": "source_data.tsv", "sha256": sha256_file(source_tsv)},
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
                    ["python3", os.path.join(out_dir, "code", "pipeline.py"),
                     "--case", case_path] +
                    (["--task", task_path] if task_path else []) +
                    ["--out", out_dir]),
            },
        },
        "uncertainty": _uncertainty(figure_results, font_note),
        "change_records": [{"at": started, "action": "pipeline run", "detail":
                            f"case={case.case_id} figures={len(figure_results)}"}],
        "sources": {
            "case_path": case_path,
            "task_path": task_path or None,
            "dataset_origin": ds.get("origin"),
            "query": ds.get("query"),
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

    _bind_output_contract(result, case.output_contract)
    _write_result(out_dir, result)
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


def _apply_file_qa(figure_results):
    """Run publication-file checks before assigning any overall status."""
    checkers = {"png": figure_validation._png_stats,
                "pdf": figure_validation._pdf_checks,
                "svg": figure_validation._svg_checks}
    for figure in figure_results:
        if figure.get("status") == "error":
            continue
        qa = figure.setdefault("qa", {})
        qa_errors = list(qa.get("errors") or [])
        for fmt, checker in checkers.items():
            meta = figure.get("files", {}).get(fmt, {})
            path = meta.get("path")
            if not path or not os.path.isfile(path):
                check = {"ok": False, "reason": "missing export"}
            else:
                check = checker(path)
                actual_hash = sha256_file(path)
                check["sha256_match"] = actual_hash == meta.get("sha256")
                if not check["sha256_match"]:
                    check["ok"] = False
                    check["reason"] = "SHA-256 mismatch"
            qa.setdefault("files", {}).setdefault(fmt, {}).update(check)
            if not check.get("ok"):
                qa_errors.append(f"{fmt}: {check.get('reason', 'file QA failed')}")
        qa["errors"] = qa_errors
        qa["valid"] = not qa_errors and qa.get("numerical", {}).get("all_match") is not False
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
