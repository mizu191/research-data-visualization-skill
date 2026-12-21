#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate the structural and scientific result contract.

Usage:
    python3 validate.py --case /input/case.json --result /app/output/result.json

Exit code 0 means every required field and export is present and all available
independent numerical checks agree.  Honest partial results remain parseable,
but they do not masquerade as a fully valid deliverable.
"""
from __future__ import annotations

import argparse
import json
import os

from validate_figures import resolve_artifact

REQUIRED_ROOT = ["case_id", "status", "summary", "figures", "evidence_map",
                 "data_to_visual_map", "uncertainty", "sources", "change_records"]
REQUIRED_FIGURE = ["figure_id", "status", "chart_type", "caption", "files",
                   "data_files", "qa"]


def _load(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _type_matches(value, declaration) -> bool:
    if value is None:
        return False
    text = str(declaration).lower()
    if "list" in text or "array" in text:
        return isinstance(value, list)
    if "dict" in text or "object" in text or "mapping" in text:
        return isinstance(value, dict)
    if "string" in text or text.strip() == "str":
        return isinstance(value, str)
    if "bool" in text:
        return isinstance(value, bool)
    if "int" in text and "print" not in text:
        return isinstance(value, int) and not isinstance(value, bool)
    return True  # descriptive contracts do not always declare a parseable type


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--result", required=True)
    args = ap.parse_args(argv)

    errors, warnings = [], []
    if not os.path.isfile(args.result):
        print(json.dumps({"valid": False, "errors": ["result.json missing"]},
                         ensure_ascii=False, indent=2))
        return 1

    result = _load(args.result)
    case = _load(args.case) if os.path.isfile(args.case) else {}

    for key in REQUIRED_ROOT:
        if key not in result:
            errors.append(f"missing root field: {key}")
    if case.get("case_id") and result.get("case_id") != case.get("case_id"):
        errors.append(f"case_id mismatch: result={result.get('case_id')} "
                      f"case={case.get('case_id')}")
    raw_status = result.get("status")
    overall = raw_status if isinstance(raw_status, str) else (raw_status or {}).get("overall")
    if overall == "error":
        errors.append(f"pipeline status is error: {result.get('summary')}")
    elif overall != "complete":
        unmet = (raw_status or {}).get("unmet", []) if isinstance(raw_status, dict) else \
            (result.get("status_detail") or {}).get("unmet", [])
        errors.append(f"pipeline status is not complete: {overall}; unmet={unmet}")

    contract = case.get("output_contract") or case.get("outputContract") or {}
    if isinstance(contract, dict) and contract:
        binding = result.get("output_contract", {}).get("binding", {})
        for key, declaration in contract.items():
            if key not in result:
                errors.append(f"output_contract root field missing: {key}")
                continue
            if binding.get(key) == "unmet" or result.get(key) is None:
                errors.append(f"output_contract field unmet: {key}")
            elif not _type_matches(result.get(key), declaration):
                errors.append(f"output_contract field '{key}' has wrong type for "
                              f"declaration {declaration!r}")

    figures = result.get("figures")
    if not isinstance(figures, list) or not figures:
        errors.append("figures is empty; at least one figure required")
    else:
        for f in figures:
            fid = f.get("figure_id", "?")
            for key in REQUIRED_FIGURE:
                if key not in f:
                    errors.append(f"figure {fid} missing field: {key}")
            status = f.get("status")
            if status == "error":
                errors.append(f"figure {fid} failed: {f.get('error')}")
                continue
            if status == "partial":
                errors.append(f"figure {fid} is partial: "
                              + "; ".join(f.get("warnings") or f.get("format_gaps") or
                                          ["incomplete QA"]))
            files = f.get("files", {})
            for fmt in ("pdf", "png", "svg"):
                if fmt not in files:
                    errors.append(f"figure {fid} missing {fmt} export")
                    continue
                path = resolve_artifact(args.result, files[fmt].get("path"))
                if not path or not os.path.isfile(path):
                    errors.append(f"figure {fid} {fmt} file not found: {path}")
            numeric = f.get("qa", {}).get("numerical", {})
            if numeric.get("all_match") is not True or numeric.get("check_count", 0) <= 0:
                errors.append(f"figure {fid} independent numerical recheck missing or mismatched")
            visual = f.get("qa", {}).get("visual", {})
            if visual.get("ok") is not True:
                errors.append(f"figure {fid} measured visual/glyph/layout QA failed")
            for element, state in (f.get("chart_elements") or {}).items():
                if state == "missing":
                    errors.append(f"figure {fid} chart element missing: {element}")
            for name in ("figure_tsv", "spec_json", "analysis_json", "lineage_json",
                         "statistics_tsv"):
                if name not in f.get("data_files", {}):
                    errors.append(f"figure {fid} missing data artifact: {name}")

    valid = not errors
    print(json.dumps({"valid": valid, "errors": errors, "warnings": warnings},
                     ensure_ascii=False, indent=2))
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
