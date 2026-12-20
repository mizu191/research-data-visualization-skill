#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""File-level publication checks for exported figures.

Every produced figure must have a non-blank >=300 dpi PNG, a PDF with embedded
fonts, an SVG with editable text, and bytes matching the recorded SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct

import numpy as np


def _load(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _png_metadata(path):
    width = height = None
    dpi_x = dpi_y = None
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return width, height, dpi_x, dpi_y
    pos = 8
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR" and len(payload) >= 8:
            width, height = struct.unpack(">II", payload[:8])
        elif kind == b"pHYs" and len(payload) >= 9:
            xppm, yppm, unit = struct.unpack(">IIB", payload[:9])
            if unit == 1:
                dpi_x = xppm * 0.0254
                dpi_y = yppm * 0.0254
        pos += 12 + length
        if kind == b"IEND":
            break
    return width, height, dpi_x, dpi_y


def _png_stats(path):
    try:
        import matplotlib.pyplot as plt
        arr = plt.imread(path)
        if arr is None or arr.size == 0:
            return {"ok": False, "reason": "empty pixel array"}
        std = float(np.std(arr))
        width, height, dpi_x, dpi_y = _png_metadata(path)
        dpi_ok = dpi_x is not None and dpi_y is not None and min(dpi_x, dpi_y) >= 299.0
        ok = std >= 1e-3 and dpi_ok
        result = {"ok": ok, "std": round(std, 5), "width_px": width,
                  "height_px": height, "dpi_x": dpi_x, "dpi_y": dpi_y,
                  "non_blank": std >= 1e-3, "dpi_at_least_300": dpi_ok}
        if not ok:
            result["reason"] = "blank" if std < 1e-3 else "missing or sub-300 dpi metadata"
        return result
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}


def _pdf_checks(path):
    with open(path, "rb") as f:
        data = f.read()
    has_fontfile = any(marker in data for marker in
                       (b"/FontFile", b"/FontFile2", b"/FontFile3"))
    return {"ok": len(data) > 0 and has_fontfile,
            "fonts_embedded": bool(has_fontfile), "bytes": len(data),
            "reason": None if has_fontfile else "no embedded font program found"}


def _svg_checks(path):
    with open(path, "r", encoding="utf-8") as f:
        data = f.read()
    has_text = bool(re.search(r"<text[\s>]", data))
    return {"ok": len(data) > 0 and has_text, "has_editable_text": has_text,
            "bytes": len(data), "reason": None if has_text else "no editable <text>"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    args = ap.parse_args(argv)

    if not os.path.isfile(args.result):
        print(json.dumps({"valid": False, "errors": ["result.json missing"]},
                         ensure_ascii=False, indent=2))
        return 1

    result = _load(args.result)
    report = {"figures": {}, "valid": True, "errors": []}
    for f in result.get("figures", []):
        fid = f.get("figure_id", "?")
        if f.get("status") == "error":
            report["figures"][fid] = {"status": "skipped_error"}
            continue
        checks = {}
        files = f.get("files", {})
        for fmt, checker in (("png", _png_stats), ("pdf", _pdf_checks), ("svg", _svg_checks)):
            path = files.get(fmt, {}).get("path")
            if not path or not os.path.isfile(path):
                checks[fmt] = {"ok": False, "reason": "missing"}
                continue
            checks[fmt] = checker(path)
            expected_hash = files.get(fmt, {}).get("sha256")
            actual_hash = _sha256(path)
            checks[fmt]["sha256_match"] = expected_hash == actual_hash
            if expected_hash and expected_hash != actual_hash:
                checks[fmt]["ok"] = False
                checks[fmt]["reason"] = "SHA-256 mismatch"
            if not checks[fmt]["ok"]:
                report["valid"] = False
                report["errors"].append(f"{fid} {fmt}: {checks[fmt].get('reason')}")
        report["figures"][fid] = {"status": f.get("status"), "checks": checks}

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
