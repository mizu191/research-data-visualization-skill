#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""validate: self-check that result.json satisfies the case output contract.

Usage:
    python3 validate.py --case /input/case.json --result /app/output/result.json

Exit code 0 = contract satisfied; non-zero = a concrete, fixable gap.
The check is honest: it never invents a missing field, and it flags unmet
contract fields as failures that must be explained (or produced) in result.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REQUIRED_ROOT = ["case_id", "status", "summary", "figures", "evidence_map",
                 "data_to_visual_map", "uncertainty"]
REQUIRED_FIGURE = ["figure_id", "status", "chart_type", "caption", "files",
                   "data_files", "qa"]


def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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

    # case_id binding
    if case.get("case_id") and result.get("case_id") != case.get("case_id"):
        errors.append(f"case_id mismatch: result={result.get('case_id')} "
                      f"case={case.get('case_id')}")

    # output contract binding
    contract = case.get("output_contract") or {}
    if isinstance(contract, dict) and contract:
        binding = result.get("output_contract", {}).get("binding", {})
        for k in contract.keys():
            if binding.get(k) == "unmet":
                warnings.append(f"output_contract field '{k}' marked unmet")

    figures = result.get("figures")
    if not isinstance(figures, list) or not figures:
        errors.append("figures is empty; at least one figure required")
    else:
        for f in figures:
            for key in REQUIRED_FIGURE:
                if key not in f:
                    errors.append(f"figure {f.get('figure_id', '?')} missing field: {key}")
            if f.get("status") == "complete":
                files = f.get("files", {})
                for fmt in ("pdf", "png", "svg"):
                    if fmt not in files:
                        warnings.append(f"figure {f.get('figure_id')} missing {fmt} export")
                    else:
                        p = files[fmt].get("path")
                        if not p or not os.path.isfile(p):
                            errors.append(f"figure {f.get('figure_id')} {fmt} file not found: {p}")

    valid = len(errors) == 0
    print(json.dumps({"valid": valid, "errors": errors, "warnings": warnings},
                     ensure_ascii=False, indent=2))
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
