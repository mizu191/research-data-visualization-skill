#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compile case/task requirements into an explicit, provenance-rich analysis plan.

Only exact column/label matches or a unique schema interpretation may fill a
missing field.  The previous first-categorical/first-continuous fallback is
intentionally absent: an arbitrary plausible plot is not a completed request.
"""
from __future__ import annotations

import hashlib
import re


def _canon_text(value):
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def _column_name(value):
    if isinstance(value, dict):
        for key in ("column", "name", "field", "variable", "key"):
            if value.get(key) is not None:
                return str(value[key])
        return None
    return str(value) if value not in (None, "") else None


def _as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def compile_analysis_plan(case: dict, task_text: str, columns: list[str],
                          dictionary: dict, col_types: dict) -> dict:
    task_text = task_text or ""
    task_fold = _canon_text(task_text)
    alias = {}
    for column in columns:
        alias.setdefault(_canon_text(column), []).append(column)
        label = dictionary.get(column, {}).get("label")
        if label:
            alias.setdefault(_canon_text(label), []).append(column)

    def resolve(value):
        name = _column_name(value)
        if name is None:
            return None, None
        if name in columns:
            return name, "case:exact-column"
        matches = alias.get(_canon_text(name), [])
        if len(matches) == 1:
            return matches[0], "case:dictionary-label"
        return name, "case:unresolved"

    def mentioned(kind=None):
        found = []
        for column in columns:
            if kind and col_types.get(column) not in _as_list(kind):
                continue
            names = [column, dictionary.get(column, {}).get("label")]
            if any(name and _canon_text(name) in task_fold for name in names):
                found.append(column)
        return found

    raw_requests = case.get("figure_requests") or case.get("figures") or []
    if isinstance(raw_requests, dict):
        raw_requests = [raw_requests]
    raw_requests = [dict(req) for req in raw_requests if isinstance(req, dict)]

    # With no structured requests, compile only an unmistakable task-level chart.
    if not raw_requests and task_text.strip():
        if re.search(r"correlation\s+(?:structure|matrix)|heatmap|相关(?:矩阵|结构)|热图",
                     task_text, re.I):
            raw_requests = [{"figure_id": "F1", "purpose": "correlation",
                             "chart_hint": "heatmap"}]
        elif re.search(r"\btrend\b|over\s+time|time\s+series|趋势|时间序列",
                       task_text, re.I):
            raw_requests = [{"figure_id": "F1", "purpose": "trend"}]
        elif re.search(r"\bcompare\b|\bcomparison\b|across\s+\w+|比较|组间",
                       task_text, re.I):
            raw_requests = [{"figure_id": "F1", "purpose": "comparison"}]

    requests, entries, issues = [], [], []
    used_ids = set()
    for index, original in enumerate(raw_requests):
        req = dict(original)
        purpose = str(req.get("purpose") or "").lower()
        hint = str(req.get("chart_hint") or req.get("chart_type") or "").lower()
        provenance = {"request_index": index, "fields": {}, "defaults": []}
        for field in ("x", "y", "group", "component"):
            aliases = {"x": ("x", "x_variable", "x_col"),
                       "y": ("y", "y_variable", "y_col"),
                       "group": ("group", "color", "colour", "by"),
                       "component": ("component", "part")}[field]
            raw = next((req.get(k) for k in aliases if req.get(k) is not None), None)
            resolved, source = resolve(raw)
            if raw is not None:
                req[field] = resolved
                provenance["fields"][field] = source
                if source == "case:unresolved":
                    issues.append(f"request {index}: unknown {field} column {resolved!r}")

        variables = req.get("variables") or req.get("variable_list")
        if variables is not None:
            resolved_vars = []
            for value in _as_list(variables):
                resolved, source = resolve(value)
                resolved_vars.append(resolved)
                if source == "case:unresolved":
                    issues.append(f"request {index}: unknown variable {resolved!r}")
            req["variables"] = resolved_vars
            provenance["fields"]["variables"] = "case:explicit-list"

        is_heatmap = hint in ("heatmap", "correlation_heatmap", "corr_heatmap", "correlation")
        if is_heatmap and not req.get("variables"):
            variables = [c for c in columns if col_types.get(c) == "continuous"]
            if len(variables) >= 2:
                req["variables"] = variables
                provenance["fields"]["variables"] = "default:all-continuous"
                provenance["defaults"].append("all continuous columns form the correlation matrix")
            else:
                issues.append(f"request {index}: heatmap needs at least two continuous columns")

        # Fill missing axes only from explicit task mentions or unique schemas.
        if purpose in ("comparison", "compare", "group", "difference"):
            if not req.get("x") and not req.get("y") and not req.get("variables"):
                cats, conts = mentioned("categorical"), mentioned("continuous")
                if len(cats) == 1 and len(conts) == 1:
                    req["x"], req["y"] = cats[0], conts[0]
                    provenance["fields"].update(x="task:unique-mentioned-pair",
                                                   y="task:unique-mentioned-pair")
                elif len(cats) == 1 and len(conts) >= 2:
                    req["variables"] = conts
                    provenance["fields"]["variables"] = "task:mentioned-wide-columns"
                elif len([c for c in columns if col_types.get(c) == "categorical"]) == 1 and \
                        len([c for c in columns if col_types.get(c) == "continuous"]) == 1:
                    req["x"] = next(c for c in columns if col_types.get(c) == "categorical")
                    req["y"] = next(c for c in columns if col_types.get(c) == "continuous")
                    provenance["fields"].update(x="schema:unique-pair", y="schema:unique-pair")
                else:
                    issues.append(f"request {index}: comparison axes are ambiguous")
        elif purpose in ("correlation", "relationship", "association", "scatter") and not is_heatmap:
            conts = mentioned("continuous")
            if (not req.get("x") or not req.get("y")) and len(conts) == 2:
                req["x"], req["y"] = conts
                provenance["fields"].update(x="task:unique-mentioned-pair",
                                               y="task:unique-mentioned-pair")
            elif not req.get("x") and not req.get("y") and \
                    len([c for c in columns if col_types.get(c) == "continuous"]) == 2:
                conts = [c for c in columns if col_types.get(c) == "continuous"]
                req["x"], req["y"] = conts
                provenance["fields"].update(x="schema:unique-pair", y="schema:unique-pair")
            elif not req.get("x") or not req.get("y"):
                issues.append(f"request {index}: correlation axes are ambiguous")
        elif purpose in ("distribution", "histogram", "density") and not req.get("x"):
            conts = mentioned("continuous")
            all_conts = [c for c in columns if col_types.get(c) == "continuous"]
            if len(conts) == 1 or len(all_conts) == 1:
                req["x"] = conts[0] if conts else all_conts[0]
                provenance["fields"]["x"] = "task:mentioned" if conts else "schema:unique"
            else:
                issues.append(f"request {index}: distribution variable is ambiguous")
        elif purpose in ("trend", "time", "time_series", "series"):
            if not req.get("x"):
                dates = [c for c in columns if col_types.get(c) == "datetime"]
                if len(dates) == 1:
                    req["x"] = dates[0]
                    provenance["fields"]["x"] = "schema:unique-datetime"
            if not req.get("y"):
                conts = mentioned("continuous")
                all_conts = [c for c in columns if col_types.get(c) == "continuous"]
                if len(conts) == 1 or len(all_conts) == 1:
                    req["y"] = conts[0] if conts else all_conts[0]
                    provenance["fields"]["y"] = "task:mentioned" if conts else "schema:unique"
                else:
                    issues.append(f"request {index}: trend response is ambiguous")

        figure_id = str(req.get("figure_id") or req.get("id") or f"F{index + 1}")
        if figure_id in used_ids:
            issues.append(f"duplicate figure_id: {figure_id}")
        used_ids.add(figure_id)
        req["figure_id"] = figure_id
        req.setdefault("fit", bool(req.get("fit_group") or req.get("fit_by_group") or
                                   req.get("fit_line") or req.get("fit") in ("ols", "OLS")))
        provenance["fields"]["fit"] = "case:explicit" if any(
            k in original for k in ("fit", "fit_group", "fit_by_group", "fit_line")) \
            else "default:no-fit"
        entries.append({"figure_id": figure_id, "purpose": purpose or None,
                        "provenance": provenance})
        requests.append(req)

    return {"schema_version": "analysis-plan/v4", "requests": requests,
            "figures": entries, "issues": list(dict.fromkeys(issues)),
            "task_sha256": hashlib.sha256(task_text.encode("utf-8")).hexdigest(),
            "policy": "exact task/column evidence or unique schema; never first-column guessing"}
