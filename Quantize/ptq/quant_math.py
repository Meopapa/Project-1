"""Core mathematical helpers for symmetric/asymmetric, linear/Q-format quantization."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def qrange_signed(bits: int) -> tuple[int, int]:
    """Signed two's-complement integer range [-2^(N-1), 2^(N-1)-1]."""
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    return qmin, qmax


def qrange_unsigned(bits: int) -> tuple[int, int]:
    """Unsigned integer range [0, 2^N - 1]."""
    return 0, (1 << bits) - 1


def compute_kurtosis(values: np.ndarray) -> float:
    """Compute Pearson kurtosis (Gaussian = 3.0)."""
    flat = values.astype(np.float64, copy=False).ravel()
    if flat.size < 4:
        return 0.0
    mean = float(flat.mean())
    centered = flat - mean
    var = float(np.mean(centered * centered))
    if var <= 1e-24:
        return 0.0
    m4 = float(np.mean(centered ** 4))
    return m4 / (var * var)


def qformat_from_scale(scale: float, floor_only: bool = True) -> tuple[float, int]:
    """Snap a positive scale to a power-of-two Q-format S = 2^(-f).

    Returns (q_scale, f). When floor_only=True, chooses f = floor(-log2(scale))
    so S >= scale (avoids clipping values inside [-alpha, alpha]).
    """
    if scale <= 0.0 or not math.isfinite(scale):
        return 1.0, 0
    neg_log2 = -math.log2(scale)
    f = math.floor(neg_log2) if floor_only else round(neg_log2)
    return float(2.0 ** (-f)), int(f)


def decompose_multiplier(m: float) -> tuple[int, int]:
    """Decompose positive real multiplier M = 2^(-n) * M0 with M0 in [0.5, 1).

    Returns (M0_int32, shift_n) where M0_int32 = round(M0 * 2^31) fits signed int32
    and reconstructed float M_hat = M0_int32 * 2^(-(31 + shift_n)).
    """
    if m <= 0.0 or not math.isfinite(m):
        return 0, 0
    mantissa, exp = math.frexp(m)  # m = mantissa * 2^exp, mantissa in [0.5, 1)
    m0_int = int(round(mantissa * (1 << 31)))
    if m0_int == (1 << 31):
        # Carry into exponent while keeping M0 in [0.5, 1)
        m0_int = 1 << 30
        exp += 1
    shift_n = -exp
    return m0_int, shift_n


def reconstruct_multiplier(m0_int32: int, shift_n: int) -> float:
    """Reconstruct real multiplier M from (M0_int32, shift_n)."""
    return float(m0_int32) * (2.0 ** (-(31 + shift_n)))


def quantize_symmetric_array(
    values: np.ndarray,
    scale: float,
    bits: int,
) -> np.ndarray:
    """Quantize float array using symmetric quantization (Z = 0)."""
    qmin, qmax = qrange_signed(bits)
    if scale <= 0.0:
        return np.zeros_like(values, dtype=np.int32)
    q = np.clip(np.rint(values.astype(np.float64) / scale), qmin, qmax).astype(np.int32)
    return q


def _kl_divergence_symmetric(
    hist: np.ndarray,
    bin_edges: np.ndarray,
    qmax: int,
) -> float:
    """Find symmetric clipping threshold alpha minimizing KL-divergence D_KL(P || Q)."""
    counts = hist.astype(np.float64)
    total = counts.sum()
    if total <= 0.0:
        return float(np.max(np.abs(bin_edges)))

    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    abs_max = float(np.max(np.abs(centers)))
    if abs_max <= 0.0:
        return 0.0

    # Fold histogram into symmetric magnitude bins |x|
    num_abs_bins = min(2048, max(64, len(counts) // 2))
    abs_edges = np.linspace(0.0, abs_max, num_abs_bins + 1)
    abs_hist = np.zeros(num_abs_bins, dtype=np.float64)
    idx = np.clip(np.searchsorted(abs_edges, np.abs(centers), side="right") - 1, 0, num_abs_bins - 1)
    np.add.at(abs_hist, idx, counts)

    num_q_bins = max(1, qmax)
    best_kl = float("inf")
    best_alpha = abs_max
    start_bin = max(num_q_bins, num_abs_bins // 4)
    step = max(1, (num_abs_bins - start_bin) // 128)

    for t_bin in range(start_bin, num_abs_bins + 1, step):
        p = abs_hist[:t_bin].copy()
        outliers = abs_hist[t_bin:].sum()
        p[-1] += outliers
        p_sum = p.sum()
        if p_sum <= 0:
            continue
        p = p / p_sum

        # Quantize t_bin bins into num_q_bins levels
        q_edges = np.linspace(0, t_bin, num_q_bins + 1)
        q_dist = np.zeros(t_bin, dtype=np.float64)
        for j in range(num_q_bins):
            lo = int(round(q_edges[j]))
            hi = int(round(q_edges[j + 1]))
            if hi <= lo:
                continue
            seg = p[lo:hi]
            non_zero = np.count_nonzero(seg)
            if non_zero > 0:
                val = seg.sum() / non_zero
                q_dist[lo:hi] = np.where(seg > 0, val, 0.0)

        q_sum = q_dist.sum()
        if q_sum <= 0:
            continue
        q_dist = q_dist / q_sum

        mask = (p > 0) & (q_dist > 0)
        kl = float(np.sum(p[mask] * np.log(p[mask] / q_dist[mask])))
        if kl < best_kl:
            best_kl = kl
            best_alpha = float(abs_edges[t_bin])

    return best_alpha


def find_symmetric_alpha(
    values: np.ndarray,
    bits: int,
    method: str = "auto",
    percentile: float = 99.9,
    kurtosis_threshold: float = 6.0,
    outlier_ratio_threshold: float = 1.25,
    mode: str = "linear",
) -> tuple[float, dict[str, float | bool | str]]:
    """Find symmetric clipping threshold alpha and diagnostics for a weight/prompt tensor."""
    flat = values.astype(np.float64, copy=False).ravel()
    abs_vals = np.abs(flat)
    abs_max = float(abs_vals.max()) if abs_vals.size else 0.0
    p_val = float(np.percentile(abs_vals, percentile)) if abs_vals.size else 0.0
    kurt = compute_kurtosis(flat)
    qmin, qmax = qrange_signed(bits)

    if abs_max <= 1e-12:
        return 0.0, {
            "abs_max": abs_max,
            "percentile": p_val,
            "kurtosis": kurt,
            "has_outlier": False,
            "selected_method": "zero",
        }

    ratio = abs_max / max(p_val, 1e-12)
    has_outlier = (ratio > outlier_ratio_threshold) or (kurt > kurtosis_threshold)

    chosen_method = method
    if method == "auto":
        chosen_method = "mse" if has_outlier else "none"

    if chosen_method == "none":
        alpha = abs_max
    elif chosen_method == "percentile":
        alpha = max(p_val, 1e-12)
    elif chosen_method == "mse":
        candidates = np.unique(
            np.concatenate(
                [
                    np.linspace(0.50, 1.00, 101) * abs_max,
                    np.array([p_val, abs_max], dtype=np.float64),
                ]
            )
        )
        candidates = candidates[candidates > 1e-12]
        # Subsample huge tensors only if needed for speed while keeping determinism.
        sample = flat
        if sample.size > 200_000:
            step = sample.size // 200_000
            sample = sample[::step]

        best_mse = float("inf")
        alpha = abs_max
        for cand in candidates:
            s = cand / qmax
            if mode == "qformat":
                s, _ = qformat_from_scale(s, floor_only=True)
            q = np.clip(np.rint(sample / s), qmin, qmax)
            deq = q * s
            mse = float(np.mean((sample - deq) ** 2))
            if mse < best_mse:
                best_mse = mse
                alpha = float(cand)
    elif chosen_method == "kl":
        hist, bin_edges = np.histogram(flat, bins=2048, range=(-abs_max, abs_max))
        alpha = _kl_divergence_symmetric(hist, bin_edges, qmax)
    else:
        raise ValueError(f"Unsupported outlier method: {method}")

    return float(max(alpha, 1e-12)), {
        "abs_max": abs_max,
        "percentile": p_val,
        "kurtosis": kurt,
        "abs_max_over_p": ratio,
        "has_outlier": bool(has_outlier),
        "selected_method": chosen_method,
    }


def _weighted_percentile_from_hist(
    hist: np.ndarray,
    bin_edges: np.ndarray,
    percentile: float,
) -> float:
    counts = hist.astype(np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    cdf = np.cumsum(counts) / total
    target = percentile / 100.0
    idx = int(np.searchsorted(cdf, target))
    idx = min(max(idx, 0), len(counts) - 1)
    return float(0.5 * (bin_edges[idx] + bin_edges[idx + 1]))


def find_symmetric_alpha_from_hist(
    hist: np.ndarray,
    bin_edges: np.ndarray,
    abs_max: float,
    bits: int,
    method: str = "auto",
    percentile: float = 99.9,
    outlier_ratio_threshold: float = 1.25,
    mode: str = "linear",
) -> tuple[float, dict[str, float | bool | str]]:
    """Find symmetric alpha from a calibration histogram (used for U_pre[t] and symmetric X)."""
    if abs_max <= 1e-12:
        return 0.0, {"abs_max": 0.0, "selected_method": "zero", "has_outlier": False}

    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weights = hist.astype(np.float64)
    total = weights.sum()
    if total <= 0:
        return abs_max, {"abs_max": abs_max, "selected_method": "none", "has_outlier": False}

    abs_centers = np.abs(centers)
    order = np.argsort(abs_centers)
    sorted_abs = abs_centers[order]
    sorted_w = weights[order]
    cdf = np.cumsum(sorted_w) / total
    p_idx = min(int(np.searchsorted(cdf, percentile / 100.0)), len(sorted_abs) - 1)
    p_val = float(sorted_abs[p_idx])

    ratio = abs_max / max(p_val, 1e-12)
    has_outlier = ratio > outlier_ratio_threshold
    chosen_method = ("mse" if has_outlier else "none") if method == "auto" else method
    qmin, qmax = qrange_signed(bits)

    if chosen_method == "none":
        alpha = abs_max
    elif chosen_method == "percentile":
        alpha = max(p_val, 1e-12)
    elif chosen_method == "mse":
        candidates = np.unique(
            np.concatenate(
                [
                    np.linspace(0.50, 1.00, 101) * abs_max,
                    np.array([p_val, abs_max], dtype=np.float64),
                ]
            )
        )
        candidates = candidates[candidates > 1e-12]
        probs = weights / total
        best_mse = float("inf")
        alpha = abs_max
        for cand in candidates:
            s = cand / qmax
            if mode == "qformat":
                s, _ = qformat_from_scale(s, floor_only=True)
            q = np.clip(np.rint(centers / s), qmin, qmax)
            deq = q * s
            mse = float(np.sum(probs * ((centers - deq) ** 2)))
            if mse < best_mse:
                best_mse = mse
                alpha = float(cand)
    elif chosen_method == "kl":
        alpha = _kl_divergence_symmetric(hist, bin_edges, qmax)
    else:
        raise ValueError(f"Unsupported activation outlier method: {method}")

    return float(max(alpha, 1e-12)), {
        "abs_max": abs_max,
        "percentile": p_val,
        "abs_max_over_p": ratio,
        "has_outlier": bool(has_outlier),
        "selected_method": chosen_method,
    }


def find_asymmetric_bounds_from_hist(
    hist: np.ndarray,
    bin_edges: np.ndarray,
    r_min_obs: float,
    r_max_obs: float,
    bits: int,
    method: str = "auto",
    percentile: float = 99.9,
    unsigned: bool = True,
    mode: str = "linear",
) -> tuple[float, float, float, int, dict[str, float | bool | str]]:
    """Find (r_min, r_max, scale, zero_point, diagnostics) for asymmetric activations."""
    qmin, qmax = qrange_unsigned(bits) if unsigned else qrange_signed(bits)
    if r_max_obs <= r_min_obs + 1e-12:
        r_min = min(r_min_obs, 0.0)
        r_max = max(r_max_obs, r_min + 1e-6)
        scale = (r_max - r_min) / (qmax - qmin)
        zp = int(np.clip(round(qmin - r_min / scale), qmin, qmax))
        return r_min, r_max, float(scale), zp, {"selected_method": "degenerate"}

    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weights = hist.astype(np.float64)
    total = weights.sum()
    probs = weights / total if total > 0 else np.zeros_like(weights)

    lo_p = _weighted_percentile_from_hist(hist, bin_edges, 100.0 - percentile) if total > 0 else r_min_obs
    hi_p = _weighted_percentile_from_hist(hist, bin_edges, percentile) if total > 0 else r_max_obs
    span = r_max_obs - r_min_obs
    p_span = max(hi_p - lo_p, 1e-12)
    has_outlier = (span / p_span) > 1.25

    chosen_method = ("mse" if has_outlier else "none") if method == "auto" else method
    if chosen_method == "none" or total <= 0:
        r_min, r_max = r_min_obs, r_max_obs
    elif chosen_method == "percentile":
        r_min, r_max = lo_p, hi_p
    elif chosen_method in ("mse", "kl"):
        # For asymmetric ranges, ensure 0 is included if tensor is non-negative.
        base_min = 0.0 if r_min_obs >= 0.0 else r_min_obs
        best_mse = float("inf")
        r_min, r_max = r_min_obs, r_max_obs
        min_cands = [0.0] if r_min_obs >= 0.0 else np.linspace(r_min_obs, lo_p, 9).tolist()
        max_cands = np.unique(
            np.concatenate(
                [
                    np.linspace(max(hi_p, base_min + 1e-6), r_max_obs, 41),
                    np.array([hi_p, r_max_obs], dtype=np.float64),
                ]
            )
        )
        for c_min in min_cands:
            for c_max in max_cands:
                if c_max <= c_min + 1e-12:
                    continue
                s = (c_max - c_min) / (qmax - qmin)
                if mode == "qformat":
                    s, _ = qformat_from_scale(s, floor_only=True)
                z = int(np.clip(round(qmin - c_min / s), qmin, qmax))
                q = np.clip(np.rint(centers / s) + z, qmin, qmax)
                deq = (q - z) * s
                mse = float(np.sum(probs * ((centers - deq) ** 2)))
                if mse < best_mse:
                    best_mse = mse
                    r_min, r_max = float(c_min), float(c_max)
    else:
        raise ValueError(f"Unsupported activation outlier method: {method}")

    # Guarantee 0 is representable for non-negative tensors (like spike rates).
    if r_min_obs >= 0.0:
        r_min = min(r_min, 0.0)
    if r_max <= r_min + 1e-12:
        r_max = r_min + 1e-6

    scale = (r_max - r_min) / (qmax - qmin)
    if mode == "qformat":
        scale, f_bits = qformat_from_scale(scale, floor_only=True)
    else:
        f_bits = None
    zp = int(np.clip(round(qmin - r_min / scale), qmin, qmax))
    diag: dict[str, float | bool | str] = {
        "r_min_obs": float(r_min_obs),
        "r_max_obs": float(r_max_obs),
        "r_min_clip": float(r_min),
        "r_max_clip": float(r_max),
        "has_outlier": bool(has_outlier),
        "selected_method": chosen_method,
    }
    if f_bits is not None:
        diag["frac_bits"] = int(f_bits)
    return float(r_min), float(r_max), float(scale), zp, diag


def compute_sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    """Signal-to-Quantization-Noise Ratio in dB."""
    r = ref.astype(np.float64, copy=False)
    e = r - approx.astype(np.float64, copy=False)
    sig_pow = float(np.mean(r * r))
    err_pow = float(np.mean(e * e))
    if err_pow <= 1e-30:
        return 120.0
    if sig_pow <= 1e-30:
        return 0.0
    return 10.0 * math.log10(sig_pow / err_pow)
