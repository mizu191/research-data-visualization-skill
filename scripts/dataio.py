#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dataio: load a research case, resolve its dataset, and clean it.

Only numpy + the Python standard library are required.  A case is a JSON
document (``/input/case.json``) that describes a dataset and one or more
``figure_requests``.  This module is defensive: it accepts several common
field spellings and, when the data file cannot be found, it reports every
path it tried instead of guessing the contents.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import sqlite3

import numpy as np

# ---------------------------------------------------------------------------
# Missing / sentinel handling
# ---------------------------------------------------------------------------

DEFAULT_MISSING_MARKERS = {"", "na", "n/a", "nan", "null", "none", ".", "-",
                           "missing", "nil", "nd", "n.a.", "inf", "-inf"}


def _is_missing(value) -> bool:
    if value is None:
        return True
    s = str(value).strip().lower()
    return s in DEFAULT_MISSING_MARKERS


def _is_finite_number(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Case loading
# ---------------------------------------------------------------------------

def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _first(obj: dict, *keys, default=None):
    for k in keys:
        if isinstance(obj, dict) and k in obj and obj[k] not in (None, "", []):
            return obj[k]
    return default


def _as_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


class Case:
    """Normalised view of a case.json document."""

    def __init__(self, raw: dict, case_path: str):
        self.raw = raw
        self.case_path = os.path.abspath(case_path)
        self.case_dir = os.path.dirname(self.case_path)
        self.case_id = str(_first(raw, "case_id", "id", "caseId") or
                           os.path.basename(self.case_dir) or "unknown")
        self.title = str(_first(raw, "title", "name") or "")
        self.output_contract = raw.get("output_contract") or raw.get("outputContract") or {}
        self.dataset_spec = raw.get("dataset") or raw.get("data") or {}
        self.figure_requests = _as_list(
            _first(raw, "figure_requests", "figureRequests", "figures", "requests", default=[])
        )
        # A case may put the requests under dataset.requests too.
        if not self.figure_requests and isinstance(self.dataset_spec, dict):
            self.figure_requests = _as_list(
                _first(self.dataset_spec, "figure_requests", "figures", "requests", default=[])
            )


# ---------------------------------------------------------------------------
# Dataset resolution
# ---------------------------------------------------------------------------

def _find_file(rel_path: str, bases: list[str]) -> str | None:
    candidates = []
    if os.path.isabs(rel_path):
        candidates.append(rel_path)
    else:
        for base in bases:
            candidates.append(os.path.join(base, rel_path))
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return None


def _ancestor_input_dirs(start_dir: str) -> list[str]:
    """Collect input/ directories walking up from ``start_dir`` (Harbor layout)."""
    dirs = []
    cur = os.path.abspath(start_dir)
    while True:
        dirs.append(cur)
        dirs.append(os.path.join(cur, "input"))
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    # Global Harbour locations last.
    dirs.append("/input")
    dirs.append("/app/work")
    return dirs


def resolve_dataset_path(spec: dict, case_dir: str) -> tuple[str | None, list[str]]:
    """Return (path, tried_paths) for a dataset file or database."""
    rel = (_first(spec, "path", "file", "filename", "url") or
           _first(spec, "db", "database", "db_path", "sqlite"))
    if rel is None:
        return None, []
    bases = _ancestor_input_dirs(case_dir)
    path = _find_file(str(rel), bases)
    return path, [os.path.join(b, str(rel)) if not os.path.isabs(str(rel)) else str(rel)
                  for b in bases]


def load_dataset(spec: dict, case_dir: str, source_path: str) -> dict:
    """Load a dataset into ``{columns: [...], rows: [list of dicts]}``.

    Supports inline ``rows``/``data``, CSV, TSV, JSON and SQLite.
    """
    # Inline rows take precedence when present.
    inline = _first(spec, "rows", "data", "records")
    if isinstance(inline, list) and inline and isinstance(inline[0], dict):
        return _rows_from_inline(inline)

    rel = _first(spec, "path", "file", "filename", "url",
                 "db", "database", "db_path", "sqlite")
    if rel is None:
        return {"columns": [], "rows": [], "error": "no dataset path or inline rows"}

    path, tried = resolve_dataset_path(spec, case_dir)
    if path is None:
        return {"columns": [], "rows": [], "error": "dataset file not found",
                "tried_paths": tried}

    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".db", ".sqlite", ".sqlite3", ".db3"):
            return _load_sqlite(path, spec)
        if ext == ".csv":
            return _load_delimited(path, ",")
        if ext in (".tsv", ".tab"):
            return _load_delimited(path, "\t")
        if ext == ".json":
            return _load_json_table(path)
        # Fallback: sniff by reading the first line.
        return _load_delimited(path, None)
    except Exception as exc:  # noqa: BLE001 - report honestly
        return {"columns": [], "rows": [], "error": f"{type(exc).__name__}: {exc}",
                "path": path}


def _rows_from_inline(rows: list[dict]) -> dict:
    columns = []
    for row in rows:
        for k in row.keys():
            if k not in columns:
                columns.append(k)
    return {"columns": columns, "rows": rows, "origin": "inline"}


def _load_sqlite(path: str, spec: dict) -> dict:
    table = _first(spec, "table", "table_name", "query")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()]
        if table is None:
            if not tables:
                return {"columns": [], "rows": [], "error": "no tables in database"}
            table = tables[0]
        cur.execute(f'SELECT * FROM "{table}"')
        columns = [d[0] for d in cur.description]
        rows = [dict(zip(columns, r)) for r in cur.fetchall()]
        return {"columns": columns, "rows": rows, "origin": f"sqlite:{os.path.basename(path)}:{table}"}
    finally:
        conn.close()


def _load_delimited(path: str, delim: str | None) -> dict:
    with open(path, "r", encoding="utf-8", newline="") as f:
        sample = f.read(8192)
    if delim is None:
        delim = "\t" if sample.count("\t") > sample.count(",") else ","
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=delim)
        columns = reader.fieldnames or []
        rows = [dict(r) for r in reader]
    return {"columns": columns, "rows": rows, "origin": os.path.basename(path)}


def _load_json_table(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return _rows_from_inline(data)
    if isinstance(data, dict):
        rows = data.get("rows") or data.get("data") or data.get("records")
        if isinstance(rows, list):
            return _rows_from_inline(rows)
    return {"columns": [], "rows": [], "error": "unsupported JSON table shape"}


# ---------------------------------------------------------------------------
# Data dictionary
# ---------------------------------------------------------------------------

def _normalise_dictionary(spec: dict) -> dict[str, dict]:
    """Return ``{column: {label, type, unit, sentinels, ...}}``."""
    entries = _as_list(_first(spec, "dictionary", "fields", "columns",
                              "data_dictionary", "schema", default=[]))
    norm = {}
    for e in entries:
        if isinstance(e, str):
            norm[e] = {"column": e, "label": e}
            continue
        if not isinstance(e, dict):
            continue
        name = _first(e, "column", "name", "field", "key", "variable")
        if name is None:
            continue
        entry = dict(e)
        entry.setdefault("label", str(name))
        norm[str(name)] = entry
    return norm


def infer_types(columns: list[str], rows: list[dict],
                dictionary: dict[str, dict]) -> dict[str, str]:
    """Classify each column as continuous / categorical / datetime / other."""
    types = {}
    for col in columns:
        if col in dictionary and dictionary[col].get("type"):
            declared = str(dictionary[col]["type"]).lower()
            if declared in ("continuous", "numeric", "numerical", "float", "integer", "int"):
                types[col] = "continuous"
            elif declared in ("categorical", "category", "factor", "nominal"):
                types[col] = "categorical"
            elif declared in ("datetime", "date", "time", "timestamp"):
                types[col] = "datetime"
            elif declared in ("ordinal", "ordered"):
                types[col] = "ordinal"
            else:
                types[col] = declared
            continue
        values = [r.get(col) for r in rows if r.get(col) is not None
                  and not _is_missing(r.get(col))]
        numeric = sum(1 for v in values if _is_finite_number(v))
        if values and numeric / len(values) >= 0.9:
            types[col] = "continuous"
        elif len(set(str(v) for v in values)) <= 0.5 * max(1, len(values)):
            types[col] = "categorical"
        else:
            types[col] = "string"
    return types


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean_dataset(columns: list[str], rows: list[dict],
                  dictionary: dict[str, dict],
                  drop_duplicates: bool = False) -> dict:
    """Clean rows and record exactly what was removed and why.

    Returns ``{columns, rows, quality, lineage}``.  Cleaning is conservative:
    duplicate rows are kept and reported unless ``drop_duplicates`` is
    explicitly true, and no value is silently imputed.
    """
    sentinel_by_col = {}
    for col in columns:
        entry = dictionary.get(col, {})
        sent = _as_list(_first(entry, "sentinels", "sentinel", "missing_values",
                               "missing", default=[]))
        sentinel_by_col[col] = {str(s).strip().lower() for s in sent if s is not None}

    seen_rows = set()
    duplicate_count = 0
    kept = []
    dropped = []
    for i, row in enumerate(rows):
        key = json.dumps({c: str(row.get(c)) for c in columns}, sort_keys=True)
        if key in seen_rows:
            duplicate_count += 1
            dropped.append({"row_index": i, "reason": "duplicate"})
            if drop_duplicates:
                continue
        else:
            seen_rows.add(key)

        clean_row = {}
        row_dropped = False
        for col in columns:
            val = row.get(col)
            if _is_missing(val):
                clean_row[col] = None
                continue
            sval = str(val).strip()
            if sval.lower() in sentinel_by_col[col]:
                clean_row[col] = None
                continue
            clean_row[col] = val
        if row_dropped:
            continue
        kept.append({"row_index": i, "values": clean_row})

    missing_counts = {c: 0 for c in columns}
    for item in kept:
        for c in columns:
            if item["values"].get(c) is None:
                missing_counts[c] += 1

    quality = {
        "n_original": len(rows),
        "n_kept": len(kept),
        "n_duplicates_removed": duplicate_count if drop_duplicates else 0,
        "duplicates_kept_and_reported": duplicate_count if not drop_duplicates else 0,
        "missing_by_column": missing_counts,
        "dropped": dropped,
        "drop_duplicates": drop_duplicates,
        "missing_markers": sorted(DEFAULT_MISSING_MARKERS),
        "sentinels": {c: sorted(sentinel_by_col[c]) for c in columns
                      if sentinel_by_col[c]},
    }
    clean_rows = [item["values"] for item in kept]
    return {"columns": columns, "rows": clean_rows, "quality": quality,
            "lineage": [{"row_index": item["row_index"]} for item in kept]}


def write_tsv(path: str, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in columns})


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
