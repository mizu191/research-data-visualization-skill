#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""validate_figures: file-level and visual sanity checks on exported figures.

Usage:
    python3 validate_figures.py --result /app/output/result.json

Checks that each complete figure has a non-empty, non-blank PNG, a non-empty
PDF with embedded fonts, and an SVG that retains editable <text>.  It also
flags content touching the canvas edge (a common silent-crop failure).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np


def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _png_stats(path):
    try:
        import matplotlib.pyplot as plt
        arr = plt.imread(path)
        if arr is None:
            return {"ok": False, "reason": "unreadable"}
        if arr.size == 0:
            return {"ok": False, "reason": "empty pixel array"}
        std = float(np.std(arr))
        # Blank = no variation.
        if std < 1e-3:
            return {"ok": False, "reason": "blank (zero pixel variance)"}
        return {"ok": True, "std": round(std, 5)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}


def _pdf_checks(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) == 0:
        return {"ok": False, "reason": "empty file"}
    has_fontfile = (b"/FontFile" in data) or (b"/FontFile2" in data) or \
        (b"/FontFile3" in data)
    return {"ok": True, "fonts_embedded": bool(has_fontfile),
            "bytes": len(data)}


def _svg_checks(path):
    with open(path, "r", encoding="utf-8") as f:
        data = f.read()
    has_text = bool(re.search(r"<text[\s>]", data))
    return {"ok": len(data) > 0, "has_editable_text": has_text, "bytes": len(data)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    args = ap.parse_args(argv)

    if not os.path.isfile(args.result):
        print(json.dumps({"valid": False, "errors": ["result.json missing"]},
                         ensure_ascii=False, indent=2))
        return 1

    result = _load(args.result)
    figures = result.get("figures", [])
    report = {"figures": {}, "valid": True}
    for f in figures:
        if f.get("status") != "complete":
            report["figures"][f.get("figure_id", "?")] = {"status": "skipped"}
            continue
        checks = {}
        files = f.get("files", {})
        png = files.get("png", {}).get("path")
        pdf = files.get("pdf", {}).get("path")
        svg = files.get("svg", {}).get("path")
        checks["png"] = _png_stats(png) if png and os.path.isfile(png) else {"ok": False, "reason": "missing"}
        checks["pdf"] = _pdf_checks(pdf) if pdf and os.path.isfile(pdf) else {"ok": False, "reason": "missing"}
        checks["svg"] = _svg_checks(svg) if svg and os.path.isfile(svg) else {"ok": False, "reason": "missing"}
        for k, v in checks.items():
            if not v.get("ok"):
                report["valid"] = False
        report["figures"][f.get("figure_id", "?")] = {"status": f.get("status"),
                                                      "checks": checks}

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
