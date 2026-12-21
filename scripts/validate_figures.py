#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent, relocation-safe publication-file validation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import xml.etree.ElementTree as ET
import zlib

import numpy as np

MM_PER_INCH = 25.4


def _load(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_artifact(result_path, declared_path):
    if not declared_path:
        return None
    result_dir = os.path.dirname(os.path.abspath(result_path))
    if os.path.isabs(declared_path):
        declared = os.path.abspath(declared_path)
        # A copied result must validate its own neighbouring deliverables. Never
        # fall back to a still-existing original absolute output directory.
        if os.path.dirname(declared) == result_dir:
            return declared
        return os.path.join(result_dir, os.path.basename(declared))
    local = os.path.join(result_dir, declared_path)
    if os.path.isfile(local):
        return local
    return declared_path


def _png_chunks(path):
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("invalid PNG signature")
    pos = 8
    chunks = []
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        crc_expected = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])[0]
        crc_actual = zlib.crc32(kind + payload) & 0xFFFFFFFF
        chunks.append((kind, payload, crc_actual == crc_expected))
        pos += 12 + length
        if kind == b"IEND":
            break
    return chunks


def _png_metadata(path):
    width = height = dpi_x = dpi_y = None
    chunks = _png_chunks(path)
    for kind, payload, _ in chunks:
        if kind == b"IHDR" and len(payload) >= 8:
            width, height = struct.unpack(">II", payload[:8])
        elif kind == b"pHYs" and len(payload) >= 9:
            xppm, yppm, unit = struct.unpack(">IIB", payload[:9])
            if unit == 1:
                dpi_x, dpi_y = xppm * 0.0254, yppm * 0.0254
    return width, height, dpi_x, dpi_y


def _png_stats(path):
    try:
        import matplotlib.pyplot as plt
        arr = plt.imread(path)
        if arr is None or arr.size == 0:
            return {"ok": False, "reason": "empty pixel array"}
        if arr.ndim == 3 and arr.shape[2] == 4:
            alpha = arr[..., 3:4]
            arr = arr[..., :3] * alpha + (1.0 - alpha)
        elif arr.ndim == 3:
            arr = arr[..., :3]
        std = float(np.std(arr))
        width, height, dpi_x, dpi_y = _png_metadata(path)
        crc_errors = [index for index, (_, _, valid) in enumerate(_png_chunks(path)) if not valid]
        dpi_ok = dpi_x is not None and dpi_y is not None and min(dpi_x, dpi_y) >= 299.0
        ok = std >= 1e-3 and dpi_ok and not crc_errors
        result = {"ok": ok, "std": round(std, 5), "width_px": width,
                  "height_px": height, "dpi_x": dpi_x, "dpi_y": dpi_y,
                  "non_blank": std >= 1e-3, "dpi_at_least_300": dpi_ok,
                  "crc_errors": crc_errors,
                  "width_mm": width / dpi_x * MM_PER_INCH if width and dpi_x else None,
                  "height_mm": height / dpi_y * MM_PER_INCH if height and dpi_y else None}
        if not ok:
            result["reason"] = ("CRC mismatch" if crc_errors else
                                "blank" if std < 1e-3 else "missing or sub-300 dpi metadata")
        return result
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}


def _pdf_checks(path):
    data = open(path, "rb").read()
    has_fontfile = any(marker in data for marker in
                       (b"/FontFile", b"/FontFile2", b"/FontFile3"))
    boxes = re.findall(rb"/MediaBox\s*\[\s*[-\d.]+\s+[-\d.]+\s+([-\d.]+)\s+([-\d.]+)\s*\]",
                       data)
    media_box = [float(boxes[0][0]), float(boxes[0][1])] if boxes else None
    return {"ok": bool(data) and has_fontfile and bool(media_box),
            "fonts_embedded": bool(has_fontfile), "bytes": len(data),
            "media_box_pt": media_box,
            "reason": None if has_fontfile and media_box else
                      "missing embedded font program or MediaBox"}


def _svg_checks(path, expected_texts=None):
    raw = open(path, "rb").read()
    root = ET.fromstring(raw)
    texts = []
    for element in root.iter():
        if element.tag.endswith("text"):
            value = "".join(element.itertext()).strip()
            if value:
                texts.append(value)
    joined = "\n".join(texts)
    missing = []
    for text in expected_texts or []:
        for line in str(text).splitlines():
            if line.strip() and line.strip() not in joined:
                missing.append(line.strip())
    width, height = root.attrib.get("width"), root.attrib.get("height")
    view_box = root.attrib.get("viewBox")
    ok = bool(raw) and bool(texts) and not missing and bool(width and height and view_box)
    return {"ok": ok, "has_editable_text": bool(texts), "text_count": len(texts),
            "missing_expected_text": missing, "width": width, "height": height,
            "viewBox": view_box, "bytes": len(raw),
            "reason": None if ok else "missing editable text, expected label, or SVG dimensions"}


def _dimension_checks(figure, checks):
    files = figure.get("files", {})
    expected_w = (files.get("png") or {}).get("width_mm")
    expected_h = (files.get("png") or {}).get("height_mm")
    png = checks.get("png", {})
    if expected_w and png.get("width_px"):
        expected_px_w = (files.get("png") or {}).get("expected_width_px")
        expected_px_h = (files.get("png") or {}).get("expected_height_px")
        ok = (png.get("width_px") == expected_px_w and png.get("height_px") == expected_px_h and
              abs(png.get("width_mm") - expected_w) <= expected_w / expected_px_w + 0.02 and
              abs(png.get("height_mm") - expected_h) <= expected_h / expected_px_h + 0.02)
        png["physical_dimensions_match"] = bool(ok)
        png["ok"] = png.get("ok", False) and ok
        if not ok:
            png["reason"] = "PNG dimensions differ from fixed canvas"
    box = (checks.get("pdf") or {}).get("media_box_pt")
    if expected_w and box:
        expected_pt = [expected_w * 72.0 / MM_PER_INCH, expected_h * 72.0 / MM_PER_INCH]
        ok = all(abs(a - b) <= 0.03 for a, b in zip(box, expected_pt))
        checks["pdf"]["physical_dimensions_match"] = bool(ok)
        checks["pdf"]["ok"] = checks["pdf"].get("ok", False) and ok
        if not ok:
            checks["pdf"]["reason"] = "PDF MediaBox differs from fixed canvas"
    return checks


def check_figure_files(figure, result_path):
    expected_texts = [record.get("text") for record in
                      (figure.get("qa", {}).get("visual", {}).get("text_records") or [])]
    checks = {}
    for fmt in ("png", "pdf", "svg"):
        meta = (figure.get("files") or {}).get(fmt) or {}
        path = resolve_artifact(result_path, meta.get("path"))
        if not path or not os.path.isfile(path):
            checks[fmt] = {"ok": False, "reason": "missing", "resolved_path": path}
            continue
        if fmt == "png":
            check = _png_stats(path)
        elif fmt == "pdf":
            check = _pdf_checks(path)
        else:
            check = _svg_checks(path, expected_texts)
        actual_hash = _sha256(path)
        check["sha256_match"] = actual_hash == meta.get("sha256")
        check["resolved_path"] = path
        if not check["sha256_match"]:
            check["ok"] = False
            check["reason"] = "SHA-256 mismatch"
        checks[fmt] = check
    return _dimension_checks(figure, checks)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    args = ap.parse_args(argv)
    if not os.path.isfile(args.result):
        print(json.dumps({"valid": False, "errors": ["result.json missing"]},
                         ensure_ascii=False, indent=2))
        return 1
    result = _load(args.result)
    figures = result.get("figures") or []
    report = {"figures": {}, "valid": bool(figures), "errors": []}
    if not figures:
        report["errors"].append("no figures delivered")
    for figure in figures:
        fid = figure.get("figure_id", "?")
        if figure.get("status") == "error":
            report["valid"] = False
            report["errors"].append(f"{fid}: error status")
            report["figures"][fid] = {"status": "error"}
            continue
        checks = check_figure_files(figure, args.result)
        report["figures"][fid] = {"status": figure.get("status"), "checks": checks}
        for fmt, check in checks.items():
            if not check.get("ok"):
                report["valid"] = False
                report["errors"].append(f"{fid} {fmt}: {check.get('reason')}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
