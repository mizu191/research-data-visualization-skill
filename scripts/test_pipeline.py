#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-test for the research-data-visualization pipeline.

Runs the deterministic pipeline on synthetic fixtures covering the edge cases
the Skill claims to handle, then asserts the expected outcome.  Usable both as
a CI check and as evidence for the verifiability criterion.

Usage:
    python3 test_pipeline.py [--keep-temp]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pipeline  # noqa: E402
from pipeline import run_pipeline  # noqa: E402


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_case(d, case_path, task_path=None):
    os.makedirs(os.path.dirname(case_path), exist_ok=True)
    with open(case_path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False)
    if task_path:
        with open(task_path, "w", encoding="utf-8") as f:
            f.write("synthetic self-test task\n")


def _fixture_basic():
    rows = []
    for sp in ("setosa", "versicolor", "virginica"):
        for i in range(6):
            base = {"setosa": (5.0, 3.4), "versicolor": (6.0, 2.8),
                    "virginica": (6.5, 3.0)}[sp]
            rows.append({"species": sp, "sepal_length_cm": round(base[0] + 0.1 * i, 2),
                         "petal_length_cm": round(base[0] * 0.6 + i * 0.05, 2)})
    return {
        "case_id": "test_basic",
        "title": "basic comparison + heatmap",
        "output_contract": {"case_id": "string", "figures": "list"},
        "dataset": {"name": "basic", "rows": rows,
                    "dictionary": [
                        {"column": "species", "label": "Species", "type": "categorical"},
                        {"column": "sepal_length_cm", "label": "Sepal length", "type": "continuous", "unit": "cm"},
                        {"column": "petal_length_cm", "label": "Petal length", "type": "continuous", "unit": "cm"},
                    ]},
        "figure_requests": [
            {"figure_id": "F1", "purpose": "comparison", "x": "species",
             "y": "sepal_length_cm", "error_bar": "se", "y_unit": "cm"},
            {"figure_id": "F2", "purpose": "correlation", "chart_hint": "heatmap"},
        ],
    }


def _fixture_messy():
    return {
        "case_id": "test_messy",
        "title": "missing, duplicates, sentinels, constant, n=1",
        "output_contract": {"case_id": "string", "figures": "list"},
        "dataset": {
            "name": "messy",
            "rows": [
                {"g": "A", "v": 1.0},
                {"g": "A", "v": 2.0},
                {"g": "A", "v": -999.0},   # sentinel
                {"g": "A", "v": 2.0},       # duplicate
                {"g": "A", "v": None},      # missing
                {"g": "B", "v": 5.0},       # n=1 group
                {"g": "C", "v": 10.0},
                {"g": "C", "v": 12.0},
                {"g": "C", "v": 11.0},
                {"g": "D", "v": 1.0},       # constant group
                {"g": "D", "v": 1.0},
                {"g": "D", "v": 1.0},
            ],
            "dictionary": [
                {"column": "g", "label": "Group", "type": "categorical"},
                {"column": "v", "label": "Value", "type": "continuous",
                 "missing_values": ["NA", "null", ""], "sentinels": ["-999"]},
            ],
        },
        "figure_requests": [
            {"figure_id": "F1", "purpose": "comparison", "x": "g", "y": "v",
             "error_bar": "sd", "significance": True},
        ],
    }


def _fixture_datetime():
    rows = [{"date": "2024-01-01", "temp_c": 3.0},
            {"date": "2024-01-02", "temp_c": 5.0},
            {"date": "2024-01-03", "temp_c": 4.5},
            {"date": "2024-01-04", "temp_c": 7.0},
            {"date": "2024-01-05", "temp_c": 8.2},
            {"date": "2024-01-06", "temp_c": 6.1}]
    return {
        "case_id": "test_datetime",
        "title": "datetime x-axis line series",
        "output_contract": {"case_id": "string", "figures": "list"},
        "dataset": {"name": "dt", "rows": rows,
                    "dictionary": [
                        {"column": "date", "label": "Date", "type": "datetime"},
                        {"column": "temp_c", "label": "Temperature", "type": "continuous", "unit": "C"},
                    ]},
        "figure_requests": [
            {"figure_id": "F1", "purpose": "trend", "x": "date", "y": "temp_c", "y_unit": "C"},
        ],
    }


def _fixture_replicates():
    # Long format: 2 treatments x 3 units x (2 or 3 technical repeats).
    rows = []
    for tr in ("ctrl", "drug"):
        for unit in (1, 2, 3):
            n_rep = 2 if unit == 2 else 3
            base = 10.0 if tr == "ctrl" else 12.0
            for r in range(n_rep):
                rows.append({"treatment": tr, "unit_id": f"{tr}-{unit}",
                             "response": round(base + unit * 0.3 + r * 0.1, 3)})
    return {
        "case_id": "test_replicates",
        "title": "technical replicates averaged before stats",
        "output_contract": {"case_id": "string", "figures": "list"},
        "dataset": {"name": "rep", "rows": rows,
                    "dictionary": [
                        {"column": "treatment", "label": "Treatment", "type": "categorical"},
                        {"column": "unit_id", "label": "Unit", "type": "categorical"},
                        {"column": "response", "label": "Response", "type": "continuous"},
                    ]},
        "figure_requests": [
            {"figure_id": "F1", "purpose": "comparison", "x": "treatment",
             "y": "response", "error_bar": "se", "unit_id": "unit_id"},
        ],
    }


def _fixture_many_categories():
    rows = [{"cat": f"c{i}", "v": float(i)} for i in range(14)]
    return {
        "case_id": "test_many_categories",
        "title": "many categories",
        "output_contract": {"case_id": "string", "figures": "list"},
        "dataset": {"name": "many", "rows": rows,
                    "dictionary": [
                        {"column": "cat", "label": "Category", "type": "categorical"},
                        {"column": "v", "label": "Value", "type": "continuous"},
                    ]},
        "figure_requests": [
            {"figure_id": "F1", "purpose": "comparison", "x": "cat", "y": "v"},
        ],
    }


def _fixture_empty():
    return {
        "case_id": "test_empty",
        "title": "empty dataset",
        "output_contract": {"case_id": "string", "figures": "list"},
        "dataset": {"name": "empty", "rows": [],
                    "dictionary": [
                        {"column": "g", "label": "Group", "type": "categorical"},
                        {"column": "v", "label": "Value", "type": "continuous"},
                    ]},
        "figure_requests": [
            {"figure_id": "F1", "purpose": "comparison", "x": "g", "y": "v"},
        ],
    }


def _fixture_sqlite(workdir):
    import sqlite3
    # Match run_case("sqlite", ...) layout: case lives in <workdir>/sqlite/input/.
    db_dir = os.path.join(workdir, "sqlite", "input")
    os.makedirs(db_dir, exist_ok=True)
    db_path = os.path.join(db_dir, "data.db")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("CREATE TABLE metadata (key TEXT, val TEXT)")
    cur.execute("INSERT INTO metadata VALUES ('source','uci')")
    cur.execute("CREATE TABLE concrete (cement REAL, slag REAL, age INTEGER, strength REAL)")
    rows = [(540, 0, 28, 79.99), (540, 0, 28, 61.89), (332, 142, 270, 40.27)]
    rows += [(540 + i % 5, 0, 28 + i % 3, 50 + i) for i in range(20)]
    cur.executemany("INSERT INTO concrete VALUES (?,?,?,?)", rows)
    conn.commit()
    conn.close()
    return {
        "case_id": "test_sqlite",
        "title": "sqlite multi-table selection",
        "output_contract": {"case_id": "string", "figures": "list"},
        "dataset": {"name": "concrete", "path": "data.db", "table": "concrete"},
        "figure_requests": [
            {"figure_id": "F1", "purpose": "correlation", "chart_hint": "heatmap"},
        ],
    }


def run_case(name, fixture, workdir):
    case_path = os.path.join(workdir, name, "input", "case.json")
    task_path = os.path.join(workdir, name, "input", "task.md")
    out_dir = os.path.join(workdir, name, "output")
    _write_case(fixture, case_path, task_path)
    result = run_pipeline(case_path, task_path, out_dir)
    return result, out_dir


CHECKS = []


def check(name, cond, detail=""):
    CHECKS.append((name, bool(cond), detail))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-temp", action="store_true")
    args = ap.parse_args()

    # Use a directory under cwd (writable in the harness and in this session).
    # tempfile.mkdtemp() is avoided because some sandboxes deny nested writes
    # inside directories it creates.
    workdir = os.path.join(os.getcwd(), f".vizkit_test_{os.getpid()}")
    os.makedirs(workdir, exist_ok=True)

    # 1. basic
    res, out = run_case("basic", _fixture_basic(), workdir)
    check("basic status complete", res["status"]["overall"] == "complete", res["status"])
    check("basic 2 figures", len(res["figures"]) == 2)
    check("basic chart_elements present",
          all("chart_elements" in f for f in res["figures"] if f.get("status") == "complete"))
    check("basic has statistics/evidence/results aliases",
          all(k in res for k in ("statistics", "evidence", "results", "anomalies")))
    f1 = next(f for f in res["figures"] if f.get("figure_id") == "F1")
    check("basic F1 is bar_with_error_points", f1.get("chart_type") == "bar_with_error_points")

    # 2. messy (missing/duplicate/sentinel/constant/n=1 + significance)
    res, out = run_case("messy", _fixture_messy(), workdir)
    q = res.get("data_quality", {})
    check("messy sentinel reported", "sentinel" in json.dumps(q).lower() or q.get("n_sentinel", 0) > 0, q)
    check("messy missing reported",
          sum(q.get("missing_by_column", {}).values()) > 0, q)
    check("messy duplicates reported", q.get("n_duplicates", 0) > 0 or "duplicate" in json.dumps(q).lower(), q)
    f1 = next(f for f in res["figures"] if f.get("figure_id") == "F1")
    check("messy significance computed", bool(f1.get("analysis", {}).get("significance")), f1.get("analysis", {}).get("significance"))
    check("messy n=1 group handled", f1.get("status") == "complete")

    # 3. datetime
    res, out = run_case("datetime", _fixture_datetime(), workdir)
    f1 = next(f for f in res["figures"] if f.get("figure_id") == "F1")
    check("datetime completes", f1.get("status") == "complete")
    check("datetime x_is_datetime", f1.get("analysis", {}).get("stats", {}).get("x_is_datetime") is True,
          f1.get("analysis", {}).get("stats", {}))

    # 4. technical replicates
    res, out = run_case("replicates", _fixture_replicates(), workdir)
    f1 = next(f for f in res["figures"] if f.get("figure_id") == "F1")
    rep = f1.get("analysis", {}).get("stats", {})
    ctrl = rep.get("ctrl", {})
    check("replicates aggregated n=3 per group", ctrl.get("n") == 3, rep)
    check("replicates complete", f1.get("status") == "complete")

    # 5. many categories
    res, out = run_case("many", _fixture_many_categories(), workdir)
    f1 = next(f for f in res["figures"] if f.get("figure_id") == "F1")
    check("many categories complete", f1.get("status") == "complete")

    # 6. empty dataset (graceful)
    res, out = run_case("empty", _fixture_empty(), workdir)
    check("empty graceful (not crash)", res["status"]["overall"] in ("error", "partial"),
          res["status"])

    # 6b. SQLite multi-table selection
    res, out = run_case("sqlite", _fixture_sqlite(workdir), workdir)
    check("sqlite origin resolved", "sqlite:" in str(res.get("sources", {}).get("dataset_origin")),
          res.get("sources", {}))
    f1 = next(f for f in res["figures"] if f.get("figure_id") == "F1")
    check("sqlite heatmap complete", f1.get("status") == "complete")

    # 7. reproducibility: run basic twice, compare artifact SHA-256.
    _, out1 = run_case("basic", _fixture_basic(), workdir)
    _, out2 = run_case("basic_b", _fixture_basic(), workdir)
    same = True
    mism = []
    for fn in sorted(os.listdir(out1)):
        if not os.path.isfile(os.path.join(out2, fn)):
            continue
        if fn.endswith((".png", ".pdf", ".svg", ".tsv")):
            if _sha(os.path.join(out1, fn)) != _sha(os.path.join(out2, fn)):
                same = False
                mism.append(fn)
    check("reproducible artifacts byte-identical", same, f"mismatch: {mism}")

    # Report.
    n_pass = sum(1 for _, ok, _ in CHECKS if ok)
    for name, ok, detail in CHECKS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))
    print(f"\n{n_pass}/{len(CHECKS)} checks passed")

    if not args.keep_temp:
        shutil.rmtree(workdir, ignore_errors=True)
    else:
        print(f"temp kept at {workdir}")
    return 0 if n_pass == len(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
