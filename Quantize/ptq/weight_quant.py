"""Step 2: Distribution analysis & symmetric RTN quantization for W_fold and prompts."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import PTQConfig
from .io import FoldedParameterSet
from .quant_math import (
    compute_sqnr_db,
    find_symmetric_alpha,
    qformat_from_scale,
    qrange_signed,
    quantize_symmetric_array,
)


@dataclass
class QuantizedWeightResult:
    """Quantized weight (or prompt vector) and full distribution diagnostics."""

    name: str
    op_type: str
    shape: tuple[int, ...]
    granularity: str  # "per_tensor" | "per_channel"
    bits: int
    mode: str
    q_weight: np.ndarray  # int32 holding signed values in [-2^(N-1), 2^(N-1)-1]
    scale: np.ndarray  # float32 scalar array (shape (1,)) or per-channel (shape (C_out,))
    frac_bits: np.ndarray | None  # int32 Q-format fractional bits (mode == "qformat")
    zero_point: int  # always 0 (symmetric)
    channel_ratio: float
    alpha: np.ndarray  # float32
    mse: float
    sqnr_db: float
    diagnostics: dict[str, Any]


def _quantize_single_tensor_symmetric(
    name: str,
    op_type: str,
    weight: np.ndarray,
    cfg: PTQConfig,
    force_per_tensor: bool = False,
) -> QuantizedWeightResult:
    qmin, qmax = qrange_signed(cfg.bits)
    w_f = weight.astype(np.float32, copy=False)

    # Measure per-output-channel amplitude ratio (axis 0) for >= 2D weights.
    if w_f.ndim >= 2:
        reduce_axes = tuple(range(1, w_f.ndim))
        ch_max = np.max(np.abs(w_f), axis=reduce_axes)
        ch_min_nonzero = float(np.min(ch_max[ch_max > 0])) if np.any(ch_max > 0) else 0.0
        ch_max_val = float(np.max(ch_max)) if ch_max.size else 0.0
        channel_ratio = ch_max_val / max(ch_min_nonzero, 1e-12) if ch_min_nonzero > 0 else 1.0
    else:
        channel_ratio = 1.0

    if force_per_tensor or w_f.ndim < 2:
        granularity = "per_tensor"
    elif cfg.weight_granularity == "per_channel":
        granularity = "per_channel"
    elif cfg.weight_granularity == "per_tensor":
        granularity = "per_tensor"
    else:
        granularity = (
            "per_channel" if channel_ratio > cfg.granularity_ratio_threshold else "per_tensor"
        )

    if granularity == "per_tensor":
        alpha_val, diag = find_symmetric_alpha(
            w_f,
            bits=cfg.bits,
            method=cfg.outlier_method,
            percentile=cfg.percentile,
            kurtosis_threshold=cfg.kurtosis_threshold,
            outlier_ratio_threshold=cfg.outlier_ratio_threshold,
            mode=cfg.mode,
        )
        raw_scale = alpha_val / qmax if alpha_val > 0 else 1.0
        if cfg.mode == "qformat":
            q_scale, f_bits = qformat_from_scale(raw_scale, floor_only=True)
            scale_arr = np.array([q_scale], dtype=np.float32)
            frac_arr: np.ndarray | None = np.array([f_bits], dtype=np.int32)
        else:
            scale_arr = np.array([raw_scale], dtype=np.float32)
            frac_arr = None
        alpha_arr = np.array([alpha_val], dtype=np.float32)
        q_w = quantize_symmetric_array(w_f, float(scale_arr[0]), cfg.bits)
        deq_w = q_w.astype(np.float32) * float(scale_arr[0])
    else:
        c_out = w_f.shape[0]
        scale_list = np.zeros(c_out, dtype=np.float32)
        alpha_list = np.zeros(c_out, dtype=np.float32)
        frac_list = np.zeros(c_out, dtype=np.int32) if cfg.mode == "qformat" else None
        q_w = np.zeros_like(w_f, dtype=np.int32)
        deq_w = np.zeros_like(w_f, dtype=np.float32)
        outlier_channels = 0
        sample_diag: dict[str, Any] = {}

        for c in range(c_out):
            w_c = w_f[c]
            alpha_c, diag_c = find_symmetric_alpha(
                w_c,
                bits=cfg.bits,
                method=cfg.outlier_method,
                percentile=cfg.percentile,
                kurtosis_threshold=cfg.kurtosis_threshold,
                outlier_ratio_threshold=cfg.outlier_ratio_threshold,
                mode=cfg.mode,
            )
            if diag_c.get("has_outlier"):
                outlier_channels += 1
            if c == 0:
                sample_diag = diag_c
            raw_scale_c = alpha_c / qmax if alpha_c > 0 else 1.0
            if cfg.mode == "qformat":
                q_scale_c, f_c = qformat_from_scale(raw_scale_c, floor_only=True)
                scale_list[c] = q_scale_c
                assert frac_list is not None
                frac_list[c] = f_c
            else:
                scale_list[c] = raw_scale_c
            alpha_list[c] = alpha_c
            q_c = quantize_symmetric_array(w_c, float(scale_list[c]), cfg.bits)
            q_w[c] = q_c
            deq_w[c] = q_c.astype(np.float32) * float(scale_list[c])

        scale_arr = scale_list
        alpha_arr = alpha_list
        frac_arr = frac_list
        diag = {
            "outlier_channels": outlier_channels,
            "total_channels": c_out,
            "selected_method": cfg.outlier_method,
            "sample_channel_0": sample_diag,
            "min_scale": float(scale_arr.min()),
            "max_scale": float(scale_arr.max()),
        }

    mse = float(np.mean((w_f.astype(np.float64) - deq_w.astype(np.float64)) ** 2))
    sqnr = compute_sqnr_db(w_f, deq_w)

    return QuantizedWeightResult(
        name=name,
        op_type=op_type,
        shape=tuple(int(s) for s in w_f.shape),
        granularity=granularity,
        bits=cfg.bits,
        mode=cfg.mode,
        q_weight=q_w,
        scale=scale_arr,
        frac_bits=frac_arr,
        zero_point=0,
        channel_ratio=float(channel_ratio),
        alpha=alpha_arr,
        mse=mse,
        sqnr_db=float(sqnr),
        diagnostics=diag,
    )


def quantize_all_weights(
    folded: FoldedParameterSet,
    cfg: PTQConfig,
) -> tuple[dict[str, QuantizedWeightResult], dict[str, QuantizedWeightResult]]:
    """Quantize all 33 Conv/Linear weights and the separate prompt vectors."""
    q_weights: dict[str, QuantizedWeightResult] = {}
    for name, layer in folded.layers.items():
        q_weights[name] = _quantize_single_tensor_symmetric(
            name=name,
            op_type=layer.op_type,
            weight=layer.weight,
            cfg=cfg,
            force_per_tensor=False,
        )

    q_prompts: dict[str, QuantizedWeightResult] = {}
    for pname, arr in folded.prompts.items():
        q_prompts[pname] = _quantize_single_tensor_symmetric(
            name=pname,
            op_type="PromptVector",
            weight=arr,
            cfg=cfg,
            force_per_tensor=True,
        )

    return q_weights, q_prompts


def save_weight_report(
    q_weights: dict[str, QuantizedWeightResult],
    q_prompts: dict[str, QuantizedWeightResult],
    report_dir: Path,
) -> tuple[Path, Path]:
    """Write JSON and CSV summary reports for Step 2 weight quantization."""
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "step2_weights.json"
    csv_path = report_dir / "step2_weights.csv"

    def _serialize(item: QuantizedWeightResult) -> dict[str, Any]:
        return {
            "name": item.name,
            "op_type": item.op_type,
            "shape": list(item.shape),
            "granularity": item.granularity,
            "bits": item.bits,
            "mode": item.mode,
            "zero_point": item.zero_point,
            "channel_ratio": round(item.channel_ratio, 4),
            "scale_summary": {
                "count": int(item.scale.size),
                "min": float(item.scale.min()),
                "max": float(item.scale.max()),
                "first": float(item.scale[0]),
            },
            "frac_bits_summary": (
                {
                    "min": int(item.frac_bits.min()),
                    "max": int(item.frac_bits.max()),
                    "first": int(item.frac_bits[0]),
                }
                if item.frac_bits is not None
                else None
            ),
            "mse": item.mse,
            "sqnr_db": round(item.sqnr_db, 3),
            "diagnostics": item.diagnostics,
        }

    payload = {
        "layers": {k: _serialize(v) for k, v in q_weights.items()},
        "prompts": {k: _serialize(v) for k, v in q_prompts.items()},
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "name",
                "op_type",
                "shape",
                "granularity",
                "channel_ratio",
                "scale_min",
                "scale_max",
                "frac_bits_first",
                "mse",
                "sqnr_db",
            ]
        )
        for item in (*q_weights.values(), *q_prompts.values()):
            writer.writerow(
                [
                    item.name,
                    item.op_type,
                    str(list(item.shape)),
                    item.granularity,
                    f"{item.channel_ratio:.3f}",
                    f"{float(item.scale.min()):.6e}",
                    f"{float(item.scale.max()):.6e}",
                    "" if item.frac_bits is None else int(item.frac_bits[0]),
                    f"{item.mse:.6e}",
                    f"{item.sqnr_db:.2f}",
                ]
            )

    return json_path, csv_path
