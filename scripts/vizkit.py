#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vizkit: deterministic publication-grade plotting helpers.

This module is deliberately dependency-light: numpy + matplotlib + the Python
standard library.  It does NOT import pandas or scipy, so it runs identically
in any environment that provides the ``scientific-python`` toolchain.

Every helper here is a pure function of its inputs; no global mutable state is
used for rendering decisions, which is what makes the end-to-end pipeline
reproducible.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from statistics import mean, pstdev, stdev

# Point matplotlib's font cache at a writable directory.  Some runtimes set
# MPLCONFIGDIR to a read-only path; we override it so matplotlib never fails
# (or writes noisy warnings) while building its font list.  Non-fatal if every
# candidate is unwritable.
def _setup_mplconfig() -> None:
    candidates: list[str] = []
    try:
        candidates.append(tempfile.mkdtemp(prefix="vizkit-mpl-"))
    except OSError:
        pass
    try:
        cwd_cfg = os.path.join(os.getcwd(), ".vizkit-mplconfig")
        os.makedirs(cwd_cfg, exist_ok=True)
        candidates.append(cwd_cfg)
    except OSError:
        pass
    for cand in candidates:
        probe = os.path.join(cand, ".write_probe")
        try:
            with open(probe, "w", encoding="utf-8") as f:
                f.write("x")
            os.remove(probe)
            os.environ["MPLCONFIGDIR"] = cand
            return
        except OSError:
            continue


_setup_mplconfig()

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless rendering; never opens a window
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Colour palettes (colour-blind safe and grayscale distinguishable)
# ---------------------------------------------------------------------------

# Okabe-Ito categorical palette (colour-blind safe; distinct under grayscale).
OKABE_ITO = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]

# Grayscale luminance rank of the Okabe-Ito palette (for optional grayscale check).
# Values are approximate relative luminance (0..1); ordering is used to advise
# remapping when only colour is available.
GRAYSCALE_LUMINANCE = {
    "#0072B2": 0.208,
    "#E69F00": 0.567,
    "#009E73": 0.332,
    "#D55E00": 0.411,
    "#CC79A7": 0.459,
    "#56B4E9": 0.596,
    "#F0E442": 0.854,
    "#000000": 0.000,
}

# Diverging colour map fixed to [-1, 1] for correlation matrices.
_DIVERGING_STOPS = {
    "red": [(0.0, 0.404, 0.404), (0.5, 1.0, 1.0), (1.0, 0.698, 0.698)],
    "green": [(0.0, 0.318, 0.318), (0.5, 1.0, 1.0), (1.0, 0.094, 0.094)],
    "blue": [(0.0, 0.702, 0.702), (0.5, 1.0, 1.0), (1.0, 0.169, 0.169)],
}
DIVERGING_CMAP = LinearSegmentedColormap("vizkit_diverging", _DIVERGING_STOPS)


def categorical_colors(n: int) -> list[str]:
    """Return ``n`` colour-blind-safe colours, cycling the Okabe-Ito palette."""
    if n <= 0:
        return []
    return [OKABE_ITO[i % len(OKABE_ITO)] for i in range(n)]


def grayscale_ordered_colors(labels: list[str]) -> dict[str, str]:
    """Map category labels to Okabe-Ito colours sorted by grayscale luminance.

    The first category gets the darkest colour, the last gets the lightest, so
    that a grayscale print preserves the ordering of the categories.  This is
    only approximate and is reported as a heuristic in ``analysis.notes``.
    """
    ordered = sorted(OKABE_ITO, key=lambda c: GRAYSCALE_LUMINANCE[c])
    unique = list(dict.fromkeys(labels))
    return {label: ordered[i % len(ordered)] for i, label in enumerate(unique)}


# ---------------------------------------------------------------------------
# Font resolution (CJK support without guessing)
# ---------------------------------------------------------------------------

_CJK_FONT_CANDIDATES = [
    "Noto Sans CJK SC", "Noto Sans CJK", "Noto Sans SC", "Source Han Sans SC",
    "Source Han Sans CN", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
    "Microsoft YaHei", "SimHei", "PingFang SC", "Hiragino Sans GB",
    "AR PL UMing CN", "Droid Sans Fallback",
]


def _cjk_regex() -> re.Pattern:
    return re.compile(
        r"[\u2E80-\u2EFF\u3000-\u303F\u3040-\u30FF\u31C0-\u31EF"
        r"\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]"
    )


def _available_fonts() -> set[str]:
    try:
        return {f.name for f in fm.fontManager.ttflist}
    except Exception:
        return set()


def needs_cjk(text: str) -> bool:
    return bool(text) and bool(_cjk_regex().search(text))


def resolve_font(sample_text: str) -> tuple[str | None, str | None]:
    """Return ``(family, fallback_note)`` for the sample text.

    Prefers a real CJK font only when the text actually contains CJK
    characters.  Returns ``family=None`` when no suitable CJK font exists and
    the text needs one, so the caller can record the limitation instead of
    silently rendering tofu boxes.
    """
    if not needs_cjk(sample_text):
        return "DejaVu Sans", None
    available = _available_fonts()
    for name in _CJK_FONT_CANDIDATES:
        if name in available:
            return name, None
    return None, "no CJK font available; CJK labels may render as boxes"


def find_cjk_font_for_labels(labels: list[str]) -> tuple[str | None, str | None]:
    joined = " ".join(str(x) for x in labels if x is not None)
    return resolve_font(joined)


# ---------------------------------------------------------------------------
# Publication theme
# ---------------------------------------------------------------------------

def apply_theme(font_family: str = "DejaVu Sans") -> None:
    rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font_family, "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "svg.fonttype": "none",       # keep editable <text> in SVG
        "pdf.fonttype": 42,           # TrueType embedding in PDF
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "hatch.linewidth": 0.4,
        "lines.markersize": 3.0,
    })


# ---------------------------------------------------------------------------
# Size / layout helpers
# ---------------------------------------------------------------------------

MM_PER_INCH = 25.4
SINGLE_COLUMN_MM = 89.0
DOUBLE_COLUMN_MM = 183.0

_VENUE_WIDTHS = {
    "single": SINGLE_COLUMN_MM,
    "double": DOUBLE_COLUMN_MM,
    "1col": SINGLE_COLUMN_MM,
    "2col": DOUBLE_COLUMN_MM,
    "89": SINGLE_COLUMN_MM,
    "183": DOUBLE_COLUMN_MM,
    "full": DOUBLE_COLUMN_MM,
}


def mm_to_inch(mm: float) -> float:
    return mm / MM_PER_INCH


def resolve_width_mm(spec: float | str | None, default_mm: float = SINGLE_COLUMN_MM) -> float:
    if spec is None:
        return default_mm
    if isinstance(spec, (int, float)):
        return float(spec)
    key = str(spec).strip().lower()
    if key in _VENUE_WIDTHS:
        return _VENUE_WIDTHS[key]
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*mm", key)
    if m:
        return float(m.group(1))
    return default_mm


def base_font_size_for(width_mm: float, height_mm: float) -> float:
    """Choose a base font size that survives a single-column shrink.

    Uses ``min(width, 1.55 * height)`` so that a wide, short canvas does not
    inflate the font and then become unreadable after being scaled down.
    """
    key_mm = min(width_mm, 1.55 * height_mm)
    # 8 pt at 89 mm single-column width; scale linearly, clamped to [6.5, 10].
    size = 8.0 * key_mm / SINGLE_COLUMN_MM
    return float(max(6.5, min(10.0, size)))


def height_for_categories(n_categories: int, base_height_mm: float,
                          row_mm: float = 7.5, max_height_mm: float = 220.0,
                          horizontal: bool = False) -> float:
    """Increase canvas height for many categories (capped)."""
    if not horizontal or n_categories <= 8:
        return base_height_mm
    return float(min(max_height_mm, base_height_mm + (n_categories - 8) * row_mm))


# ---------------------------------------------------------------------------
# Statistics (explicit, reproducible; no silent zero-for-undefined)
# ---------------------------------------------------------------------------

def sample_stats(values: list[float]) -> dict:
    """Return n, mean, sd, se, ci95.  Undefined values are ``None``, never 0."""
    arr = np.asarray([float(v) for v in values if _is_finite(v)], dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "se": None, "ci95": None}
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n >= 2 else None
    se = sd / math.sqrt(n) if (sd is not None and n >= 2) else None
    ci95 = None
    if se is not None:
        # t(0.975, n-1) approximation is fine for n>=2 and documented as such.
        t = _t975(n - 1)
        ci95 = float(se * t)
    return {"n": n, "mean": m, "sd": sd, "se": se, "ci95": ci95}


def _t975(df: int) -> float:
    """Two-sided 95% t critical value; exact table up to 30 then 1.96 fallback."""
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
        13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
        19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
        25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    }
    return table.get(df, 1.96)


def pearson_r(x: list[float], y: list[float]) -> dict:
    """Pairwise-complete Pearson correlation; None when undefined."""
    xs = [float(a) for a in x]
    ys = [float(b) for b in y]
    pairs = [(a, b) for a, b in zip(xs, ys) if _is_finite(a) and _is_finite(b)]
    n = len(pairs)
    if n < 3:
        return {"n": n, "r": None, "p": None, "reason": "fewer than 3 complete pairs"}
    ax = np.array([p[0] for p in pairs])
    ay = np.array([p[1] for p in pairs])
    if float(np.std(ax)) == 0.0 or float(np.std(ay)) == 0.0:
        return {"n": n, "r": None, "p": None, "reason": "zero variance (constant variable)"}
    r = float(np.corrcoef(ax, ay)[0, 1])
    # two-sided p via t transform; documented as approximate for n>=3.
    if abs(r) >= 1.0:
        p = 0.0
    else:
        t = r * math.sqrt((n - 2) / (1 - r * r))
        p = _two_tailed_t_p(t, n - 2)
    return {"n": n, "r": r, "p": p, "reason": None}


def _two_tailed_t_p(t: float, df: int) -> float:
    """Approximate two-sided p from Student t (incomplete beta via series)."""
    t = abs(float(t))
    x = df / (df + t * t)
    ib = _incomplete_beta(x, df / 2.0, 0.5)
    return float(ib)


def _incomplete_beta(x: float, a: float, b: float, eps: float = 1e-12) -> float:
    """Regularized incomplete beta function I_x(a,b), continued-fraction method."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1.0 - x) * b - lbeta) / a
    f = 1.0
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return front * (f * h - 1.0)


def ols_fit(x: list[float], y: list[float]) -> dict:
    """Ordinary least squares with 95% mean-confidence band."""
    xs = [float(a) for a in x]
    ys = [float(b) for b in y]
    pairs = [(a, b) for a, b in zip(xs, ys) if _is_finite(a) and _is_finite(b)]
    n = len(pairs)
    if n < 2:
        return {"n": n, "slope": None, "intercept": None, "r2": None}
    ax = np.array([p[0] for p in pairs])
    ay = np.array([p[1] for p in pairs])
    if float(np.std(ax)) == 0.0:
        return {"n": n, "slope": None, "intercept": None, "r2": None,
                "reason": "zero variance in x"}
    slope, intercept = float(np.polyfit(ax, ay, 1)[0]), float(np.polyfit(ax, ay, 1)[1])
    yhat = slope * ax + intercept
    ss_res = float(np.sum((ay - yhat) ** 2))
    ss_tot = float(np.sum((ay - float(np.mean(ay))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot != 0.0 else None
    return {"n": n, "slope": slope, "intercept": intercept, "r2": r2, "reason": None}


def confidence_band(x: list[float], y: list[float], fit: dict, n_points: int = 100) -> dict:
    """95% confidence band for the OLS mean response."""
    if fit.get("slope") is None:
        return {"xs": [], "lower": [], "upper": []}
    xs = np.array([float(a) for a in x])
    ys = np.array([float(b) for b in y])
    pairs = [(a, b) for a, b in zip(xs, ys) if _is_finite(a) and _is_finite(b)]
    ax = np.array([p[0] for p in pairs])
    ay = np.array([p[1] for p in pairs])
    n = ax.size
    slope = fit["slope"]
    intercept = fit["intercept"]
    x0 = float(np.min(ax))
    x1 = float(np.max(ax))
    grid = np.linspace(x0, x1, n_points)
    xbar = float(np.mean(ax))
    sxx = float(np.sum((ax - xbar) ** 2))
    yhat = slope * ax + intercept
    mse = float(np.sum((ay - yhat) ** 2) / (n - 2)) if n > 2 else 0.0
    t = _t975(n - 2) if n > 2 else 1.96
    se_mean = np.sqrt(mse * (1.0 / n + (grid - xbar) ** 2 / sxx))
    band = t * se_mean
    mean_line = slope * grid + intercept
    return {"xs": grid.tolist(), "mean": mean_line.tolist(),
            "lower": (mean_line - band).tolist(), "upper": (mean_line + band).tolist()}


def _is_finite(v) -> bool:
    try:
        f = float(v)
        return math.isfinite(f)
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def save_figure(fig, out_base: str, dpi: int = 600, formats: list[str] | None = None) -> dict:
    """Save a figure as PDF, PNG and SVG; return per-format metadata.

    PDF and SVG metadata timestamps are normalised to the Unix epoch so that a
    fresh run produces byte-identical files (the PNG is already deterministic).
    """
    formats = formats or ["pdf", "png", "svg"]
    saved = {}
    for fmt in formats:
        path = f"{out_base}.{fmt}"
        if fmt == "png":
            fig.savefig(path, dpi=max(300, dpi), bbox_inches="tight")
        elif fmt == "pdf":
            fig.savefig(path, format="pdf", bbox_inches="tight")
            _normalize_pdf_metadata(path)
        elif fmt == "svg":
            fig.savefig(path, format="svg", bbox_inches="tight")
            _normalize_svg_metadata(path)
        else:
            continue
        saved[fmt] = {"path": path, "bytes": os.path.getsize(path),
                      "sha256": sha256_file(path)}
    return saved


def _normalize_svg_metadata(path: str) -> None:
    """Make SVG exports byte-deterministic.

    Fixes the ``<dc:date>`` timestamp and rewrites matplotlib's per-run random
    path ids (``m<hash>``) into sequential ids ``m0, m1, ...`` in definition
    order.  All cross-references are rewritten with the same mapping.
    """
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    content = re.sub(
        r"<dc:date>[^<]*</dc:date>",
        "<dc:date>1970-01-01T00:00:00Z</dc:date>",
        content,
    )
    # matplotlib emits per-run random ids (m<hash>, p<hash>, c<hash>,
    # C<i>_<j>_<hash>, ...).  Rename every internal id to a sequential id0..N
    # in definition order; all cross-references are rewritten with the same map.
    ids: list[str] = []
    seen: set[str] = set()
    for m in re.finditer(r'id="([^"]+)"', content):
        oid = m.group(1)
        if oid not in seen:
            seen.add(oid)
            ids.append(oid)
    # Longest first avoids substring collisions during replacement.
    for i, oid in enumerate(sorted(ids, key=len, reverse=True)):
        content = re.sub(
            r"(?<![A-Za-z0-9_.-])" + re.escape(oid) + r"(?![A-Za-z0-9_.-])",
            f"id{i}",
            content,
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _normalize_pdf_metadata(path: str) -> None:
    """Replace PDF CreationDate/ModDate with a fixed, same-length value.

    Same-length replacement preserves the xref byte offsets, so the document
    structure is untouched and only the timestamp metadata changes.
    """
    with open(path, "rb") as f:
        data = f.read()
    fixed = b"(D:19700101000000+00'00')"
    for key in (b"/CreationDate", b"/ModDate"):
        pattern = re.compile(re.escape(key) + rb" \(D:[^)]*\)")
        data = pattern.sub(key + b" " + fixed, data)
    with open(path, "wb") as f:
        f.write(data)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json_or_none(path: str):
    """Return parsed JSON or None (missing file / invalid JSON)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def stable_seed(*parts) -> int:
    """Deterministic integer seed from string parts (no PYTHONHASHSEED drift)."""
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x00")
    return int(h.hexdigest()[:8], 16)


def json_dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False,
                      default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
