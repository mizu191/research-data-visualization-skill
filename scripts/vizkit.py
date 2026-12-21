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

import functools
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

def relative_luminance(color: str) -> float:
    """WCAG/sRGB relative luminance after conversion to linear RGB."""
    value = color.lstrip("#")
    channels = [int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
              for v in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast_ratio(color_a: str, color_b: str = "#FFFFFF") -> float:
    a, b = relative_luminance(color_a), relative_luminance(color_b)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


GRAYSCALE_LUMINANCE = {color: relative_luminance(color) for color in OKABE_ITO}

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
    try:
        entries = [f for f in fm.fontManager.ttflist if f.name in _CJK_FONT_CANDIDATES]
    except Exception:
        entries = []
    # Prefer a genuine regular face.  A family name alone is insufficient:
    # some systems expose only a Thin (100) Noto face, and requesting "normal"
    # then produces findfont warnings and inconsistent glyph widths.
    for name in _CJK_FONT_CANDIDATES:
        if any(f.name == name and f.style == "normal" and
               (f.weight == 400 or f.weight == "normal") for f in entries):
            return name, None
    for name in _CJK_FONT_CANDIDATES:
        if any(f.name == name for f in entries):
            return name, f"CJK font {name} has no regular (400) face; using available face"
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
        "savefig.bbox": None,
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
        # Exact t quantile (numerically inverted), including non-integer df.
        t = _t975(n - 1)
        ci95 = float(se * t)
    return {"n": n, "mean": m, "sd": sd, "se": se, "ci95": ci95}


@functools.lru_cache(maxsize=2048)
def _t975(df: float) -> float:
    """Student-t 0.975 quantile by numerical inversion of its exact CDF.

    This avoids the former silent switch to 1.96 for df>30, which understated
    the claimed 95% interval (for example, df=49 requires 2.009575...).
    """
    df = float(df)
    if not math.isfinite(df) or df <= 0:
        return float("nan")
    lo, hi = 0.0, 2.0
    while _two_tailed_t_p(hi, df) > 0.05 and hi < 1e6:
        hi *= 2.0
    for _ in range(90):
        mid = (lo + hi) / 2.0
        if _two_tailed_t_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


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


def _two_tailed_t_p(t: float, df: float) -> float:
    """Exact two-sided Student-t tail probability from the regularized beta."""
    t = abs(float(t))
    df = float(df)
    if not math.isfinite(t) or not math.isfinite(df) or df <= 0:
        return 0.0 if math.isinf(t) and math.isfinite(df) and df > 0 else float("nan")
    x = df / (df + t * t)
    return _checked_probability(_incomplete_beta(x, df / 2.0, 0.5), "Student-t")


def _checked_probability(value: float, label: str) -> float:
    """Permit only floating-point-scale excursions outside [0, 1]."""
    value = float(value)
    if not math.isfinite(value):
        raise ArithmeticError(f"{label} probability is not finite: {value}")
    if value < -1e-12 or value > 1.0 + 1e-12:
        raise ArithmeticError(f"{label} probability outside [0,1]: {value}")
    return min(1.0, max(0.0, value))


def _beta_continued_fraction(x: float, a: float, b: float,
                             eps: float = 1e-16, max_iter: int = 400) -> float:
    """Modified Lentz continued fraction for the incomplete beta kernel."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = tiny if abs(d) < tiny else d
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = tiny if abs(d) < tiny else d
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            return h
    raise ArithmeticError("incomplete-beta continued fraction did not converge")


def _incomplete_beta(x: float, a: float, b: float, eps: float = 1e-16) -> float:
    """Regularized I_x(a,b) with the standard symmetry transform.

    Directly evaluating the continued fraction near x=1 is catastrophically
    inaccurate for t and F survival probabilities.  The complementary fraction
    is therefore used on the numerically stable side of the distribution.
    """
    x, a, b = float(x), float(a), float(b)
    if a <= 0 or b <= 0 or not all(math.isfinite(v) for v in (x, a, b)):
        return float("nan")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if x < (a + 1.0) / (a + b + 2.0):
        front = math.exp(a * math.log(x) + b * math.log1p(-x) - log_beta)
        return front * _beta_continued_fraction(x, a, b, eps) / a
    complement = 1.0 - x
    front = math.exp(b * math.log(complement) + a * math.log1p(-complement) - log_beta)
    return 1.0 - front * _beta_continued_fraction(complement, b, a, eps) / b


def _regularized_gamma_lower(a: float, x: float, terms: int = 2000) -> float:
    """Regularized lower incomplete gamma P(a, x) via series (x < a+1)."""
    gln = math.lgamma(a)
    ap = a
    delta = 1.0 / a
    total = delta
    for _ in range(terms):
        ap += 1.0
        delta *= x / ap
        total += delta
        if abs(delta) < abs(total) * 1e-15:
            break
    return total * math.exp(-x + a * math.log(x) - gln)


def _regularized_gamma_upper_cf(a: float, x: float, terms: int = 2000) -> float:
    """Regularized upper incomplete gamma Q(a, x) via Lentz continued fraction."""
    gln = math.lgamma(a)
    b = x + 1.0 - a
    c = 1e300  # 1/FPMIN: a large initial value, not a tiny one
    d = 1.0 / b
    h = d
    for i in range(1, terms):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def _regularized_gamma_upper(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x)."""
    if x < 0.0 or a <= 0.0:
        return float("nan")
    if x == 0.0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - _regularized_gamma_lower(a, x)
    return _regularized_gamma_upper_cf(a, x)


def chi2_sf(x: float, df: float) -> float:
    """Chi-square survival function (right-tail p-value)."""
    if x < 0.0 or df <= 0.0:
        return float("nan")
    return _checked_probability(_regularized_gamma_upper(df / 2.0, x / 2.0),
                                "chi-square")


def f_dist_sf(f: float, df1: float, df2: float) -> float:
    """F survival function (right-tail p-value)."""
    if f < 0.0 or df1 <= 0.0 or df2 <= 0.0:
        return float("nan")
    x = df2 / (df2 + df1 * f)
    return _checked_probability(_incomplete_beta(x, df2 / 2.0, df1 / 2.0),
                                "F distribution")


def welch_t_test(a: list[float], b: list[float]) -> dict:
    """Welch's two-sample t-test (unequal variance, two-sided)."""
    xa = np.array([float(v) for v in a if _is_finite(v)])
    xb = np.array([float(v) for v in b if _is_finite(v)])
    na, nb = int(xa.size), int(xb.size)
    if na < 2 or nb < 2:
        return {"n1": na, "n2": nb, "t": None, "df": None, "p": None,
                "reason": "need >=2 observations per group"}
    va, vb = float(np.var(xa, ddof=1)), float(np.var(xb, ddof=1))
    if va == 0.0 and vb == 0.0:
        return {"n1": na, "n2": nb, "t": None, "df": None, "p": None,
                "reason": "both groups have zero variance"}
    se = math.sqrt(va / na + vb / nb)
    t = float((np.mean(xa) - np.mean(xb)) / se)
    num = (va / na + vb / nb) ** 2
    den = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    df = float(num / den) if den > 0 else float(na + nb - 2)
    p = float(_two_tailed_t_p(t, df))
    return {"n1": na, "n2": nb, "t": t, "df": df, "p": p, "reason": None}


def one_way_anova(groups: list[list[float]]) -> dict:
    """One-way ANOVA F-test (k >= 2 groups)."""
    arrs = [np.array([float(v) for v in g if _is_finite(v)]) for g in groups]
    arrs = [a for a in arrs if a.size > 0]
    k = len(arrs)
    if k < 2:
        return {"k": k, "F": None, "df1": None, "df2": None, "p": None,
                "reason": "need >=2 groups"}
    n_total = int(sum(a.size for a in arrs))
    grand = float(np.concatenate(arrs).mean()) if n_total else 0.0
    ss_between = float(sum(a.size * (a.mean() - grand) ** 2 for a in arrs))
    ss_within = float(sum(((a - a.mean()) ** 2).sum() for a in arrs))
    df1 = k - 1
    df2 = n_total - k
    if df2 <= 0 or ss_within == 0.0:
        return {"k": k, "F": None, "df1": df1, "df2": df2, "p": None,
                "reason": "zero within-group variance or insufficient df"}
    f = (ss_between / df1) / (ss_within / df2)
    p = f_dist_sf(f, df1, df2)
    return {"k": k, "F": f, "df1": df1, "df2": df2, "p": p, "reason": None}


def _average_ranks(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Midranks and the tie sum ``sum(t^3-t)`` used by rank tests."""
    values = np.asarray(values, dtype=float)
    n = int(values.size)
    ranks = np.empty(n, dtype=float)
    idx = np.argsort(values, kind="mergesort")
    sorted_vals = values[idx]
    tie_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg = (i + j + 2) / 2.0
        for m in range(i, j + 1):
            ranks[idx[m]] = avg
        t = j - i + 1
        if t > 1:
            tie_sum += t ** 3 - t
        i = j + 1
    return ranks, tie_sum


def kruskal_wallis(groups: list[list[float]]) -> dict:
    """Kruskal-Wallis H test with the standard correction for tied ranks."""
    arrs = [np.array([float(v) for v in g if _is_finite(v)]) for g in groups]
    arrs = [a for a in arrs if a.size > 0]
    k = len(arrs)
    if k < 2:
        return {"k": k, "H": None, "df": None, "p": None, "reason": "need >=2 groups"}
    all_vals = np.concatenate(arrs)
    n = int(all_vals.size)
    ranks, tie_sum = _average_ranks(all_vals)
    rank_sums = []
    start = 0
    for a in arrs:
        rank_sums.append(float(ranks[start:start + a.size].sum()))
        start += a.size
    h_raw = 12.0 / (n * (n + 1)) * sum(
        rs ** 2 / a.size for rs, a in zip(rank_sums, arrs)) - 3.0 * (n + 1)
    correction = 1.0 - tie_sum / (n ** 3 - n) if n > 1 else 0.0
    if correction <= 0.0:
        return {"k": k, "H": None, "df": k - 1, "p": 1.0,
                "tie_correction": correction, "reason": "all observations are tied"}
    h = h_raw / correction
    df = k - 1
    p = chi2_sf(h, df)
    return {"k": k, "H": h, "H_uncorrected": h_raw, "df": df, "p": p,
            "tie_correction": correction, "reason": None}


def mann_whitney_u(a: list[float], b: list[float]) -> dict:
    """Two-sided Mann-Whitney U, normal approximation with tie/continuity correction.

    Used as a rank-based post-hoc companion to Kruskal-Wallis.  The asymptotic
    approximation is explicit in the returned method metadata; no exact-test
    claim is made for small samples.
    """
    xa = np.array([float(v) for v in a if _is_finite(v)])
    xb = np.array([float(v) for v in b if _is_finite(v)])
    n1, n2 = int(xa.size), int(xb.size)
    if n1 < 1 or n2 < 1:
        return {"n1": n1, "n2": n2, "U": None, "z": None, "p": None,
                "reason": "need >=1 observation per group"}
    pooled = np.concatenate([xa, xb])
    n = n1 + n2
    ranks, tie_sum = _average_ranks(pooled)
    r1 = float(ranks[:n1].sum())
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u = max(u1, u2)
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_sum / (n * (n - 1)))
    if var <= 0.0:
        return {"n1": n1, "n2": n2, "U": u, "z": None, "p": 1.0,
                "reason": "all observations are tied"}
    z = max(0.0, (u - mu - 0.5) / math.sqrt(var))
    p = math.erfc(z / math.sqrt(2.0))
    return {"n1": n1, "n2": n2, "U": u, "z": z, "p": min(1.0, p),
            "reason": None, "method": "normal approximation with tie and continuity correction"}


def dunn_posthoc(groups: dict) -> list[dict]:
    """Dunn pairwise rank comparisons using the pooled Kruskal-Wallis ranks.

    The tie correction uses all groups, unlike a set of separately re-ranked
    Mann-Whitney tests.  p-values are asymptotic normal and two-sided; Holm
    adjustment is applied by the caller across the complete family.
    """
    names = [name for name, values in groups.items() if values is not None and len(values) > 0]
    arrays = {name: np.asarray([float(x) for x in groups[name] if _is_finite(x)])
              for name in names}
    arrays = {name: arr for name, arr in arrays.items() if arr.size}
    names = list(arrays)
    pooled = np.concatenate([arrays[name] for name in names])
    n_total = int(pooled.size)
    ranks, tie_sum = _average_ranks(pooled)
    rank_means = {}
    start = 0
    for name in names:
        size = int(arrays[name].size)
        rank_means[name] = float(np.mean(ranks[start:start + size]))
        start += size
    base_var = n_total * (n_total + 1) / 12.0
    if n_total > 1:
        base_var -= tie_sum / (12.0 * (n_total - 1))
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            na, nb = int(arrays[a].size), int(arrays[b].size)
            var = base_var * (1.0 / na + 1.0 / nb)
            if var <= 0:
                pairs.append({"a": a, "b": b, "n1": na, "n2": nb, "z": None,
                              "p": None, "reason": "zero pooled rank variance"})
                continue
            z = abs(rank_means[a] - rank_means[b]) / math.sqrt(var)
            p = math.erfc(z / math.sqrt(2.0))
            pairs.append({"a": a, "b": b, "n1": na, "n2": nb, "z": float(z),
                          "mean_rank_1": rank_means[a], "mean_rank_2": rank_means[b],
                          "p": _checked_probability(p, "Dunn"), "reason": None,
                          "method": "Dunn pooled-rank normal approximation"})
    return pairs


def _holm_adjust(pairs: list[dict]) -> None:
    """Add Holm-adjusted p-values in place, leaving untestable pairs as null."""
    valid = [(i, p["p"]) for i, p in enumerate(pairs) if p.get("p") is not None]
    valid.sort(key=lambda item: item[1])
    m = len(valid)
    running = 0.0
    for rank, (idx, p) in enumerate(valid):
        adjusted = min(1.0, (m - rank) * p)
        running = max(running, adjusted)
        pairs[idx]["p_adjusted"] = running
    for p in pairs:
        if p.get("p") is None:
            p["p_adjusted"] = None


def normality_heuristic(x: list[float]) -> dict:
    """Skewness / excess kurtosis and a documented, conservative normality flag.

    This is a screening heuristic, not a formal Shapiro-Wilk test: a group is
    flagged non-normal when |skewness| >= 2 or |excess kurtosis| >= 7, which is
    permissive enough to avoid over-claiming non-normality for small samples.
    """
    a = np.array([float(v) for v in x if _is_finite(v)])
    n = int(a.size)
    if n < 3:
        return {"n": n, "skewness": None, "excess_kurtosis": None,
                "approximately_normal": None, "reason": "n<3"}
    m = float(a.mean())
    sd = float(a.std(ddof=1))
    if sd == 0.0:
        return {"n": n, "skewness": 0.0, "excess_kurtosis": 0.0,
                "approximately_normal": False, "reason": "constant (zero variance)"}
    skew = float(((a - m) ** 3).mean() / sd ** 3)
    kurt = float(((a - m) ** 4).mean() / sd ** 4) - 3.0
    approx_normal = bool(abs(skew) < 2.0 and abs(kurt) < 7.0)
    return {"n": n, "skewness": skew, "excess_kurtosis": kurt,
            "approximately_normal": approx_normal, "reason": None}


def pairwise_significance(groups: dict, alpha: float = 0.05) -> dict:
    """Compute a documented significance summary across >=2 named groups.

    Groups is ``{name: [values]}``.  When exactly two groups are supplied a
    Welch t-test is used; for three or more groups a one-way ANOVA is used when
    every group is approximately normal, otherwise a Kruskal-Wallis H test.
    Returns p-values and a label per pair (``ns``, ``*``, ``**``, ``***``) but
    leaves the decision to the caller, which must state the method in the
    caption.
    """
    names = [n for n, v in groups.items() if isinstance(v, list) and v]
    arrays = {n: np.array([float(x) for x in groups[n] if _is_finite(x)]) for n in names}
    arrays = {n: a for n, a in arrays.items() if a.size > 0}
    names = list(arrays.keys())
    if len(names) < 2:
        return {"method": None, "test": None, "p": None, "pairs": [], "reason": "need >=2 groups"}

    if len(names) == 2:
        a, b = arrays[names[0]], arrays[names[1]]
        res = welch_t_test(a.tolist(), b.tolist())
        pair = {"a": names[0], "b": names[1], **res}
        pair["p_adjusted"] = res["p"]
        pair["label"] = _sig_label(res["p"], alpha)
        return {"method": "Welch t-test (two-sided, unequal variance)",
                "test": "Welch t-test", "pairs": [pair],
                "omnibus": res, "reason": res.get("reason")}

    normal = all(normality_heuristic(a.tolist()).get("approximately_normal") is not False
                 for a in arrays.values())
    if normal:
        res = one_way_anova([arrays[n].tolist() for n in names])
        test = "one-way ANOVA"
        pairwise_name = "Welch t-tests"
        base = res.get("p")
        pairs = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                stat = welch_t_test(arrays[names[i]].tolist(), arrays[names[j]].tolist())
                pairs.append({"a": names[i], "b": names[j], **stat})
    else:
        res = kruskal_wallis([arrays[n].tolist() for n in names])
        test = "Kruskal-Wallis"
        pairwise_name = "Dunn pooled-rank tests"
        base = res.get("p")
        pairs = dunn_posthoc(arrays)
    _holm_adjust(pairs)
    for p in pairs:
        p["label"] = _sig_label(p.get("p_adjusted"), alpha)
    method = (f"{test} omnibus; pairwise {pairwise_name} with Holm correction")
    return {"method": method, "test": test, "omnibus_p": base, "omnibus": res,
            "pairs": pairs, "reason": res.get("reason"),
            "multiple_comparison_correction": "Holm",
            "note": "stars use Holm-adjusted pairwise p-values; untestable pairs "
                    "retain a null p-value and an explicit reason"}


def _sig_label(p, alpha=0.05):
    if p is None:
        return ""
    if p >= alpha:
        return "ns"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    return "*"


# ---------------------------------------------------------------------------
# Datetime helpers
# ---------------------------------------------------------------------------

def parse_datetime(value):
    """Parse a scalar into an ordinal float or return None."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    import datetime as _dt
    try:
        parsed = _dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        parsed = None
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d",
                    "%Y/%m/%d", "%Y-%m-%dT%H:%M:%S.%f", "%Y%m%d"):
            try:
                parsed = _dt.datetime.strptime(s, fmt)
                break
            except ValueError:
                continue
    if parsed is not None:
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=_dt.timezone.utc)
        return parsed.astimezone(_dt.timezone.utc).timestamp()
    # numeric fallback
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def is_datetime_like(values: list) -> bool:
    """Return True when most non-null values parse as dates but not as numbers."""
    vals = [v for v in values if v is not None and str(v).strip() != ""]
    if not vals:
        return False
    numeric = sum(1 for v in vals if _is_finite(v))
    if numeric / len(vals) > 0.9:
        return False
    import datetime as _dt
    date_like = 0
    for v in vals:
        s = str(v).strip()
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%dT%H:%M:%S",
                    "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f"):
            try:
                _dt.datetime.strptime(s, fmt)
                date_like += 1
                break
            except ValueError:
                continue
    return date_like / len(vals) > 0.9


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
    if n <= 2:
        # The residual degrees of freedom are zero, so a 95% mean-confidence
        # band is undefined.  A two-point fit may still be drawn, but it must
        # not be presented as a zero-width confidence interval.
        return {"xs": [], "mean": [], "lower": [], "upper": [],
                "reason": "95% confidence band undefined for n<=2"}
    slope = fit["slope"]
    intercept = fit["intercept"]
    x0 = float(np.min(ax))
    x1 = float(np.max(ax))
    grid = np.linspace(x0, x1, n_points)
    xbar = float(np.mean(ax))
    sxx = float(np.sum((ax - xbar) ** 2))
    yhat = slope * ax + intercept
    mse = float(np.sum((ay - yhat) ** 2) / (n - 2))
    t = _t975(n - 2)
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
    fig.canvas.draw()
    width_in, height_in = (float(v) for v in fig.get_size_inches())
    effective_dpi = max(300, int(dpi))
    for fmt in formats:
        path = f"{out_base}.{fmt}"
        if fmt == "png":
            fig.savefig(path, dpi=effective_dpi, facecolor="white")
        elif fmt == "pdf":
            fig.savefig(path, format="pdf", facecolor="white")
            _normalize_pdf_metadata(path)
        elif fmt == "svg":
            fig.savefig(path, format="svg", facecolor="white")
            _normalize_svg_metadata(path)
        else:
            continue
        saved[fmt] = {"path": path, "bytes": os.path.getsize(path),
                      "sha256": sha256_file(path),
                      "width_mm": width_in * MM_PER_INCH,
                      "height_mm": height_in * MM_PER_INCH,
                      "dpi": effective_dpi if fmt == "png" else None,
                      "expected_width_px": int(width_in * effective_dpi) if fmt == "png" else None,
                      "expected_height_px": int(height_in * effective_dpi) if fmt == "png" else None}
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
    """Strict RFC 8259 JSON: non-finite numbers become explicit null values."""
    return json.dumps(_json_sanitize(obj), ensure_ascii=False, indent=2,
                      sort_keys=False, allow_nan=False, default=_json_default)


def _json_sanitize(value):
    if isinstance(value, dict):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_sanitize(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
