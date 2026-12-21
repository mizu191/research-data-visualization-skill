#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-command entry point: render, validate, and summarise one case.

    python3 -B run_case.py --case /input/case.json --task /input/task.md --out /app/output

Runs pipeline.py, then both strict validators, and prints one JSON summary.
Exit code 0 means every validator passed.  A non-zero code never means that
outputs are missing: result.json, figures and report.md are still written and
the summary lists the exact warnings to report.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pipeline  # noqa: E402
import validate  # noqa: E402
import validate_figures  # noqa: E402


def _capture(function, argv):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = function(argv)
    try:
        report = json.loads(buffer.getvalue())
    except ValueError:
        report = {"raw": buffer.getvalue()[-2000:]}
    return code, report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render and validate one visualization case")
    parser.add_argument("--case", required=True)
    parser.add_argument("--task", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    result = pipeline.run_pipeline(args.case, args.task, args.out)
    result_path = os.path.join(args.out, "result.json")
    contract_code, contract_report = _capture(
        validate.main, ["--case", args.case, "--result", result_path])
    file_code, file_report = _capture(
        validate_figures.main, ["--result", result_path])
    status = result.get("status")
    summary = {
        "case_id": result.get("case_id"),
        "overall_status": status if isinstance(status, str) else (status or {}).get("overall"),
        "figures": [{
            "figure_id": figure.get("figure_id"),
            "status": figure.get("status"),
            "chart_type": figure.get("chart_type"),
            "caption": figure.get("caption"),
            "error": figure.get("error"),
            "warnings": figure.get("warnings") or [],
            "files": {fmt: meta.get("path") for fmt, meta in (figure.get("files") or {}).items()},
        } for figure in result.get("figures") or []],
        "validators": {
            "contract_valid": contract_code == 0,
            "publication_files_valid": file_code == 0,
            "contract_errors": contract_report.get("errors", []) if isinstance(contract_report, dict) else [],
            "file_errors": file_report.get("errors", []) if isinstance(file_report, dict) else [],
        },
        "outputs": {
            "result_json": result_path,
            "report": os.path.join(args.out, "report.md") if os.path.isfile(os.path.join(args.out, "report.md")) else None,
            "data_dictionary": os.path.join(args.out, "data_dictionary.md") if os.path.isfile(os.path.join(args.out, "data_dictionary.md")) else None,
            "all_figures_pdf": os.path.join(args.out, "all_figures.pdf") if os.path.isfile(os.path.join(args.out, "all_figures.pdf")) else None,
        },
        "uncertainty": [u for u in (result.get("uncertainty") or []) if u],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if contract_code == 0 and file_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
