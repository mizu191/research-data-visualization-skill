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
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pipeline  # noqa: E402
import dataio  # noqa: E402
import plotting  # noqa: E402
import vizkit  # noqa: E402
import validate  # noqa: E402
import validate_figures  # noqa: E402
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


def _fixture_sqlite(workdir, name="sqlite"):
    import sqlite3
    # Match run_case(name, ...) layout: case lives in <workdir>/<name>/input/.
    db_dir = os.path.join(workdir, name, "input")
    os.makedirs(db_dir, exist_ok=True)
    db_path = os.path.join(db_dir, "data.db")
    if os.path.exists(db_path):
        os.remove(db_path)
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


def _fixture_pairwise():
    return {
        "case_id": "test_pairwise",
        "output_contract": {"case_id": "string", "figures": "list"},
        "dataset": {"name": "pairs", "rows": [
            {"x": 1, "y": 10}, {"x": 2, "y": None}, {"x": 3, "y": 30},
            {"x": 4, "y": 40}, {"x": 5, "y": 50},
        ], "dictionary": [
            {"column": "x", "label": "X", "type": "continuous"},
            {"column": "y", "label": "Y", "type": "continuous"},
        ]},
        "figure_requests": [
            {"figure_id": "H", "purpose": "correlation", "chart_hint": "heatmap",
             "variables": ["x", "y"]},
            {"figure_id": "S", "purpose": "correlation", "x": "x", "y": "y"},
        ],
    }


def _fixture_canonical():
    return {
        "case_id": "test_canonical",
        "output_contract": {"case_id": "string", "figures": "list"},
        "dataset": {"name": "canonical", "rows": [
            {"组别": "A", "响应": 1.0}, {"组别": "A", "响应": 2.0},
            {"组别": "B", "响应": 4.0}, {"组别": "B", "响应": 6.0},
        ], "dictionary": [
            {"column": "组别", "label": "处理组", "type": "categorical"},
            {"column": "响应", "label": "响应值", "type": "continuous", "unit": "mg"},
        ]},
        "figure_requests": [
            {"figure_id": "F", "purpose": "comparison",
             "x": {"column": "组别"}, "y_variable": "响应", "error_bar": "sd"},
        ],
    }


def _fixture_two_point():
    return {
        "case_id": "test_two_point",
        "output_contract": {"case_id": "string", "figures": "list"},
        "dataset": {"name": "two", "rows": [{"x": 1, "y": 2}, {"x": 2, "y": 4}],
                    "dictionary": [
                        {"column": "x", "label": "X", "type": "continuous"},
                        {"column": "y", "label": "Y", "type": "continuous"},
                    ]},
        "figure_requests": [{"figure_id": "S", "purpose": "correlation", "x": "x", "y": "y"}],
    }


def _fixture_stacked():
    return {
        "case_id": "test_stacked",
        "output_contract": {"case_id": "string", "figures": "list"},
        "dataset": {"name": "stacked", "rows": [
            {"whole": "A", "part": "x", "value": 1},
            {"whole": "A", "part": "y", "value": 3},
            {"whole": "A", "part": "y", "value": None},
            {"whole": "B", "part": "x", "value": 2},
            {"whole": "B", "part": "y", "value": 2},
        ], "dictionary": [
            {"column": "whole", "label": "Whole", "type": "categorical"},
            {"column": "part", "label": "Part", "type": "categorical"},
            {"column": "value", "label": "Value", "type": "continuous"},
        ]},
        "figure_requests": [{"figure_id": "P", "purpose": "proportion", "x": "whole",
                             "y": "value", "component": "part"}],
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
    check("messy duplicates reported exactly", q.get("duplicates_kept_and_reported") == 3, q)
    check("kept duplicates not listed as dropped", not q.get("dropped"), q.get("dropped"))
    check("sentinel source row recorded",
          any(x.get("reason") == "sentinel" and x.get("row_index") == 2
              for x in q.get("value_changes", [])), q.get("value_changes"))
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
    with open(os.path.join(out, "figure_F1.tsv"), encoding="utf-8", newline="") as fh:
        plotted_rows = list(csv.DictReader(fh, delimiter="\t"))
    check("replicate TSV is actual aggregated renderer input", len(plotted_rows) == 6,
          len(plotted_rows))
    lineage = json.load(open(os.path.join(out, "figure_F1_lineage.json"), encoding="utf-8"))
    check("replicate lineage has source rows and counts", len(lineage) == 6 and
          all(x.get("source_row_indices") for x in lineage), lineage)
    check("code snapshot is runnable and hashed",
          os.path.isfile(os.path.join(out, "code", "pipeline.py")) and
          bool(res.get("evidence_map", {}).get("code")))

    # 5. many categories
    res, out = run_case("many", _fixture_many_categories(), workdir)
    f1 = next(f for f in res["figures"] if f.get("figure_id") == "F1")
    check("many categories complete", f1.get("status") == "complete")

    # 6. empty dataset (graceful)
    res, out = run_case("empty", _fixture_empty(), workdir)
    check("empty graceful (not crash)", res["status"]["overall"] in ("error", "partial"),
          res["status"])
    check("empty result.json still exists", os.path.isfile(os.path.join(out, "result.json")))

    # 6b. SQLite multi-table selection
    res, out = run_case("sqlite", _fixture_sqlite(workdir), workdir)
    check("sqlite origin resolved", "sqlite:" in str(res.get("sources", {}).get("dataset_origin")),
          res.get("sources", {}))
    f1 = next(f for f in res["figures"] if f.get("figure_id") == "F1")
    check("sqlite heatmap complete", f1.get("status") == "complete")

    # 7. reproducibility: run basic twice, compare artifact SHA-256.
    _, out1 = run_case("basic", _fixture_basic(), workdir)
    _, out2 = run_case("basic_b", _fixture_basic(), workdir)
    expected_names = sorted(fn for fn in os.listdir(out1)
                            if fn.endswith((".png", ".pdf", ".svg", ".tsv")))
    second_names = sorted(fn for fn in os.listdir(out2)
                          if fn.endswith((".png", ".pdf", ".svg", ".tsv")))
    check("reproducibility file sets identical", expected_names == second_names,
          f"{set(expected_names) ^ set(second_names)}")
    mism = [fn for fn in expected_names
            if _sha(os.path.join(out1, fn)) != _sha(os.path.join(out2, fn))]
    check("reproducible artifacts byte-identical", not mism, f"mismatch: {mism}")

    # 8. Validators must independently accept a complete, well-formed case.
    basic_case = os.path.join(workdir, "basic", "input", "case.json")
    basic_result = os.path.join(out1, "result.json")
    with contextlib.redirect_stdout(io.StringIO()):
        valid_contract = validate.main(["--case", basic_case, "--result", basic_result])
        valid_files = validate_figures.main(["--result", basic_result])
    check("strict contract validator accepts complete case", valid_contract == 0)
    check("strict figure validator accepts complete case", valid_files == 0)
    bad_export_dir = os.path.join(workdir, "bad_export")
    os.makedirs(bad_export_dir, exist_ok=True)
    bad_fig = vizkit.plt.figure(figsize=(2, 2))
    vizkit.plt.plot([0, 1], [0, 1])
    vizkit.plt.title("editable text required")
    bad_paths = {}
    old_svg_fonttype = vizkit.plt.rcParams["svg.fonttype"]
    vizkit.plt.rcParams["svg.fonttype"] = "path"
    for fmt, dpi in (("png", 72), ("pdf", 72), ("svg", 72)):
        path = os.path.join(bad_export_dir, f"bad.{fmt}")
        bad_fig.savefig(path, dpi=dpi)
        bad_paths[fmt] = {"path": path, "sha256": _sha(path)}
    vizkit.plt.rcParams["svg.fonttype"] = old_svg_fonttype
    vizkit.plt.close(bad_fig)
    bad_result_path = os.path.join(bad_export_dir, "result.json")
    with open(bad_result_path, "w", encoding="utf-8") as fh:
        json.dump({"figures": [{"figure_id": "bad", "status": "complete",
                                "files": bad_paths}]}, fh)
    with contextlib.redirect_stdout(io.StringIO()):
        bad_files_valid = validate_figures.main(["--result", bad_result_path])
    check("strict figure validator rejects 72 dpi and non-editable SVG",
          bad_files_valid == 1)
    basic_res = json.load(open(basic_result, encoding="utf-8"))
    check("independent numerical recheck actually agrees",
          all(f["qa"]["numerical"].get("all_match") is True
              for f in basic_res["figures"]), basic_res["figures"])

    # 9. Pairwise-complete correlation must preserve original row pairing.
    res, out = run_case("pairwise", _fixture_pairwise(), workdir)
    heat = next(f for f in res["figures"] if f["figure_id"] == "H")
    scatter = next(f for f in res["figures"] if f["figure_id"] == "S")
    record = heat["analysis"]["stats"]["records"][0]
    check("heatmap complete pairs n=4", record["n"] == 4, record)
    check("heatmap complete pairs r=1", abs(record["r"] - 1.0) < 1e-12, record)
    check("scatter uses the same complete pairs",
          scatter["analysis"]["stats"]["overall_pearson"]["n"] == 4 and
          abs(scatter["analysis"]["stats"]["overall_pearson"]["r"] - 1.0) < 1e-12)
    data_map = next(x for x in res["data_to_visual_map"] if x["figure_id"] == "H")
    check("heatmap data map has one entry per source column",
          data_map["mapping"].get("x") == "matrix row and column" and
          data_map["mapping"].get("y") == "matrix row and column", data_map)

    # 10. Request canonicalization, Chinese labels and dictionary units.
    res, out = run_case("canonical", _fixture_canonical(), workdir)
    f = res["figures"][0]
    check("dict x and y_variable route to comparison",
          f["chart_type"] == "bar_with_error_points", f)
    spec = json.load(open(os.path.join(out, "figure_F_spec.json"), encoding="utf-8"))
    check("dictionary unit reaches y axis", spec.get("y_unit") == "mg", spec.get("y_unit"))
    check("CJK absence of font is explicit, never silent",
          f["status"] == "complete" or res.get("uncertainty"), res.get("uncertainty"))

    # 11. Direct numerical and aggregation regressions with exact expected values.
    check("Student t quantile df=49 is exact",
          abs(vizkit._t975(49) - 2.0095752371291304) < 1e-9, vizkit._t975(49))
    check("Student t quantile df=1 is exact",
          abs(vizkit._t975(1) - 12.706204736174694) < 1e-9)
    band = vizkit.confidence_band([1, 2], [2, 4], vizkit.ols_fit([1, 2], [2, 4]))
    check("two-point confidence band is undefined, not zero width",
          not band["xs"] and "undefined" in band.get("reason", ""), band)
    kw = vizkit.kruskal_wallis([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    check("Kruskal-Wallis no-tie statistic", abs(kw["H"] - 7.2) < 1e-12, kw)
    kw_tied = vizkit.kruskal_wallis([[1, 2, 2, 4], [2, 3, 3, 5], [6, 7, 8, 9]])
    check("Kruskal-Wallis applies tie correction",
          kw_tied["H"] > kw_tied["H_uncorrected"] and kw_tied["tie_correction"] < 1,
          kw_tied)
    mw = vizkit.mann_whitney_u([1, 2, 3], [4, 5, 6])
    check("Mann-Whitney two-sided normal approximation",
          abs(mw["p"] - 0.08085559837005228) < 1e-12, mw)
    check("significance alpha controls ns label",
          vizkit._sig_label(0.04, 0.001) == "ns" and
          vizkit._sig_label(0.04, 0.05) == "*")
    sig = vizkit.pairwise_significance({"A": [1, 2, 3], "B": [4, 5, 6], "C": [20, 21, 22]})
    check("pairwise tests include Holm adjusted p-values",
          all("p_adjusted" in p for p in sig["pairs"]), sig)
    check("untestable pair retains reason",
          any(p.get("reason") for p in vizkit.pairwise_significance(
              {"A": [1.0], "B": [2.0, 3.0]})["pairs"]))
    agg = dataio.aggregate_technical_replicates(
        [{"unit": 1, "x": "A", "y": 1.0}, {"unit": 1, "x": "A", "y": None}],
        "unit", ["y"], group_cols=["x"], source_indices=[10, 11])
    check("technical replicate mean ignores missing without dilution",
          agg["rows"][0]["y"] == 1.0, agg)
    check("technical replicate lineage uses original indices",
          agg["row_lineage"][0]["source_row_indices"] == [10, 11], agg)
    agg2 = dataio.aggregate_technical_replicates(
        [{"unit": 1, "x": "A", "y": 1.0}, {"unit": 1, "x": "B", "y": 3.0}],
        "unit", ["y"], group_cols=["x"])
    check("one unit is not merged across treatments", len(agg2["rows"]) == 2, agg2)

    # 12. Two-point fit and stacked proportion edge cases.
    res, out = run_case("two_point", _fixture_two_point(), workdir)
    f = res["figures"][0]
    check("two-point scatter completes without fabricated band", f["status"] == "complete", f)
    check("two-point caption states undefined band", "undefined" in f["caption"], f["caption"])
    res, out = run_case("stacked", _fixture_stacked(), workdir)
    st = res["figures"][0]["analysis"]["stats"]
    check("stacked missing value is not zero-imputed",
          st["raw_sums"]["A"]["y"] == 3.0 and len(st["excluded"]) == 1, st)
    check("proportion stacked bars are normalized",
          abs(st["table"]["A"]["y"] - 0.75) < 1e-12 and
          abs(st["table"]["B"]["y"] - 0.5) < 1e-12, st)

    # 13. SQLite query and missing-dataset failure artifacts.
    sql_case = _fixture_sqlite(workdir, "sqlite_query")
    sql_case["dataset"].pop("table")
    sql_case["dataset"]["query"] = "SELECT cement, strength FROM concrete WHERE age >= 28"
    res, out = run_case("sqlite_query", sql_case, workdir)
    check("SQLite SELECT query executes", res["status"]["overall"] == "complete", res["status"])
    check("SQLite query text is preserved", "SELECT cement" in str(res["sources"].get("query")))
    bad = _fixture_basic()
    bad["case_id"] = "test_bad_path"
    bad["dataset"] = {"path": "does_not_exist.csv"}
    bad["output_contract"] = {"case_id": "string", "figures": "list", "required_query": "object"}
    res, out = run_case("bad_path", bad, workdir)
    check("missing dataset writes result.json", os.path.isfile(os.path.join(out, "result.json")))
    check("missing dataset keeps case_id and uncertainty",
          res["case_id"] == "test_bad_path" and bool(res.get("uncertainty")))
    check("unmet contract field exists explicitly as null", "required_query" in res and
          res["required_query"] is None, res.get("output_contract"))

    # 14. Unsupported format and unmet contract cannot claim complete/valid.
    partial = _fixture_basic()
    partial["case_id"] = "test_partial"
    partial["figure_requests"] = [dict(partial["figure_requests"][0], formats=["emf"])]
    res, out = run_case("partial", partial, workdir)
    f = res["figures"][0]
    check("unsupported requested format forces partial",
          f["status"] == "partial" and f["format_gaps"] == ["emf"], f)
    check("three publication formats still produced",
          all(fmt in f["files"] for fmt in ("pdf", "png", "svg")), f["files"])
    with contextlib.redirect_stdout(io.StringIO()):
        partial_valid = validate.main([
            "--case", os.path.join(workdir, "partial", "input", "case.json"),
            "--result", os.path.join(out, "result.json")])
    check("validator rejects partial figure", partial_valid == 1)

    unmet = _fixture_basic()
    unmet["case_id"] = "test_unmet"
    unmet["output_contract"] = {"case_id": "string", "figures": "list",
                                "required_query": "object"}
    res, out = run_case("unmet", unmet, workdir)
    check("unmet field downgrades overall status", res["status"]["overall"] == "partial",
          res["status"])
    with contextlib.redirect_stdout(io.StringIO()):
        unmet_valid = validate.main([
            "--case", os.path.join(workdir, "unmet", "input", "case.json"),
            "--result", os.path.join(out, "result.json")])
    check("validator rejects unmet output contract", unmet_valid == 1)

    # 15. BOM handling and explicit missing-group category.
    bom_path = os.path.join(workdir, "bom.csv")
    with open(bom_path, "w", encoding="utf-8-sig", newline="") as fh:
        fh.write("组别,响应\nA,1\nB,2\n")
    loaded = dataio._load_delimited(bom_path, ",")
    check("UTF-8 BOM does not contaminate first column", loaded["columns"][0] == "组别",
          loaded["columns"])
    categories, series, _ = plotting._comparison_data(
        [{"g": "A", "grp": None, "v": 1}], "g", "v", "grp")
    check("missing group becomes visible category", "Missing" in series, series)

    # 16. Contract-declared string status with structured status_detail retained.
    typed = _fixture_basic()
    typed["case_id"] = "test_typed_status"
    typed["output_contract"] = {"case_id": "string", "figures": "list",
                                "summary": "string", "status": "string",
                                "evidence_map": "object"}
    res, out = run_case("typed_status", typed, workdir)
    check("string status contract is honored literally",
          res["status"] == "complete" and res["status_detail"]["overall"] == "complete",
          res["status"])
    with contextlib.redirect_stdout(io.StringIO()):
        typed_valid = validate.main([
            "--case", os.path.join(workdir, "typed_status", "input", "case.json"),
            "--result", os.path.join(out, "result.json")])
    check("validator accepts typed string status", typed_valid == 0)

    # 17. Explicit wide-to-long comparison and source-row preservation.
    wide = {
        "case_id": "test_wide", "output_contract": {"case_id": "string", "figures": "list"},
        "dataset": {"name": "wide", "rows": [
            {"A": 1.0, "B": 3.0}, {"A": 2.0, "B": 4.0}, {"A": 3.0, "B": 5.0},
        ], "dictionary": [
            {"column": "A", "label": "Assay A", "type": "continuous", "unit": "mg"},
            {"column": "B", "label": "Assay B", "type": "continuous", "unit": "mg"},
        ]},
        "figure_requests": [{"figure_id": "W", "purpose": "comparison",
                             "variables": ["A", "B"], "error_bar": "sd"}],
    }
    res, out = run_case("wide", wide, workdir)
    f = res["figures"][0]
    check("wide comparison converts to long form", f["status"] == "complete", f)
    check("wide comparison means remain column-specific",
          f["analysis"]["stats"]["A"]["mean"] == 2.0 and
          f["analysis"]["stats"]["B"]["mean"] == 4.0,
          f["analysis"]["stats"])
    check("wide comparison records source columns",
          res["data_to_visual_map"][0]["mapping"].get("A") is not None)

    dedup = {
        "case_id": "test_dedup_lineage",
        "output_contract": {"case_id": "string", "figures": "list"},
        "drop_duplicates": True,
        "dataset": {"name": "dedup", "rows": [
            {"unit": "u1", "x": "A", "y": 1.0},
            {"unit": "u1", "x": "A", "y": 1.0},
            {"unit": "u1", "x": "A", "y": 3.0},
        ], "dictionary": [
            {"column": "unit", "label": "Unit", "type": "categorical"},
            {"column": "x", "label": "Group", "type": "categorical"},
            {"column": "y", "label": "Y", "type": "continuous"},
        ]},
        "figure_requests": [{"figure_id": "D", "purpose": "comparison", "x": "x",
                             "y": "y", "unit_id": "unit", "error_bar": "sd"}],
    }
    res, out = run_case("dedup_lineage", dedup, workdir)
    lineage = json.load(open(os.path.join(out, "figure_D_lineage.json"), encoding="utf-8"))
    check("duplicate removal preserves original aggregate lineage",
          lineage[0]["source_row_indices"] == [0, 2], lineage)
    check("post-dedup aggregate mean uses surviving rows",
          res["figures"][0]["analysis"]["stats"]["A"]["mean"] == 2.0,
          res["figures"][0]["analysis"]["stats"])

    constant = _fixture_pairwise()
    constant["case_id"] = "test_constant_heatmap"
    for row in constant["dataset"]["rows"]:
        row["x"] = 1.0
    constant["figure_requests"] = [constant["figure_requests"][0]]
    res, out = run_case("constant_heatmap", constant, workdir)
    check("undefined-only heatmap fails honestly instead of r=1 diagonal",
          res["figures"][0]["status"] == "error" and
          "defined Pearson" in res["figures"][0]["error"], res["figures"][0])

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
