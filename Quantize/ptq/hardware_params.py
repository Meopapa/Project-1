"""Step 4: Fused hardware parameters (INT32 q_bias, rescale M0/n or shift k, LIF q_Vth & k_beta)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import CalibrationResult, LIFCalibrationParams
from .config import LOGIT_OUTPUT_LAYERS, PTQConfig
from .io import FoldedParameterSet
from .quant_math import decompose_multiplier, qrange_signed
from .weight_quant import QuantizedWeightResult


@dataclass
class HardwareLayerParams:
    """Fused integer execution parameters for one Conv1d/Conv2d/Linear layer."""

    name: str
    op_type: str
    input_type: str  # "spike" | "continuous"
    granularity: str  # "per_tensor" | "per_channel"
    bits: int
    mode: str
    q_weight: np.ndarray  # int32 holding signed N-bit values
    s_w: np.ndarray  # float32 weight scale (shape (1,) or (C_out,))
    f_w: np.ndarray | None  # int32 weight Q-format fractional bits (mode == "qformat")
    q_bias: np.ndarray  # int32 (qb - Z_X * sum(qW) for linear/no-pad; qb for padded conv)
    q_bias_raw: np.ndarray  # int32 qb before Z_X subtraction (needed for exact padded Conv offset)
    zx: int
    sx: float
    fx: int | None
    x_unsigned: bool
    x_bits: int
    zy: int
    sy: float  # S_U for LIF-fed layers, S_Y for `head`
    fy: int | None
    y_bits: int
    out_target_lif: str | None
    has_padding_zp_offset: bool
    # Rescale factors: shape (1,) for per_tensor or (C_out,) for per_channel
    rescale_m: np.ndarray  # float64 exact ratio M
    rescale_m0: np.ndarray | None  # int32 fixed-point M0 (mode == "linear")
    rescale_shift_n: np.ndarray | None  # int32 shift n (mode == "linear")
    qformat_shift_k: np.ndarray | None  # int32 shift k (mode == "qformat")
    identity_rescale: bool


@dataclass
class HardwareLIFParams:
    """Integer parameters for a single MultiStepLIFNode."""

    name: str
    u_bits: int
    scale_u: float
    frac_bits_u: int | None
    q_vth: int
    beta_mode: str
    beta: float
    k_beta: int | None  # beta = 1 - 2^(-k_beta)
    q_beta: int | None  # round(beta * 2^B)
    beta_fixed_bits: int | None
    input_shift_k: int  # 1/tau = 0.5 = 2^(-1)
    su_eq_sw_applied: bool


@dataclass
class HardwareParameterSet:
    """Complete hardware-ready integer parameters for export and simulation."""

    layers: dict[str, HardwareLayerParams]
    lifs: dict[str, HardwareLIFParams]
    prompts: dict[str, QuantizedWeightResult]


def _find_target_lif(layer_name: str, lifs: dict[str, LIFCalibrationParams]) -> str | None:
    if layer_name in LOGIT_OUTPUT_LAYERS:
        return None
    for suffix in ("_conv", "_linear"):
        if layer_name.endswith(suffix):
            cand = layer_name[: -len(suffix)] + "_lif"
            if cand in lifs:
                return cand
    return None


def _compute_bias_and_zp(
    layer_name: str,
    b_fold: np.ndarray,
    q_w: np.ndarray,
    s_w: np.ndarray,
    s_x: float,
    z_x: int,
    op_type: str,
    padding: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute INT32 raw bias qb and zero-point compensated q_bias."""
    s_b = s_w.astype(np.float64) * float(s_x)
    s_b_safe = np.where(s_b > 0.0, s_b, 1.0)
    q_b = np.rint(b_fold.astype(np.float64) / s_b_safe).astype(np.int64)
    q_b = np.clip(q_b, -(1 << 31), (1 << 31) - 1).astype(np.int32)

    if z_x == 0:
        return q_b.copy(), q_b.copy(), False

    has_pad = (op_type in ("Conv1d", "Conv2d")) and any(p > 0 for p in padding)
    if has_pad:
        # For padded convolutions, Z_X offset varies at border pixels because
        # zero-padding inserts 0 instead of Z_X. Store raw q_b and handle exact
        # Conv(qW, Z_X) offset in integer execution.
        return q_b.copy(), q_b.copy(), True

    # For Linear and padding==0 Conv: q_bias = q_b - Z_X * sum(q_W) over non-output axes
    sum_axes = tuple(range(1, q_w.ndim))
    w_sum = q_w.astype(np.int64).sum(axis=sum_axes)
    q_bias = q_b.astype(np.int64) - int(z_x) * w_sum
    q_bias = np.clip(q_bias, -(1 << 31), (1 << 31) - 1).astype(np.int32)
    return q_bias, q_b, False


def build_hardware_params(
    folded: FoldedParameterSet,
    q_weights: dict[str, QuantizedWeightResult],
    q_prompts: dict[str, QuantizedWeightResult],
    calib: CalibrationResult,
    cfg: PTQConfig,
) -> HardwareParameterSet:
    """Fuse Step 2 weights and Step 3 calibration into hardware-ready integer parameters."""
    hw_layers: dict[str, HardwareLayerParams] = {}

    for name, layer in folded.layers.items():
        qw_res = q_weights[name]
        s_w = qw_res.scale.astype(np.float64)
        f_w = qw_res.frac_bits

        if layer.input_type == "continuous":
            in_p = calib.inputs[name]
            s_x = float(in_p.scale)
            z_x = int(in_p.zero_point)
            f_x = in_p.frac_bits
            x_unsigned = bool(in_p.unsigned)
            x_bits = int(in_p.bits)
        else:
            # SNN spike / residual-spike input: exact integers {0, 1, ..., K}
            s_x = 1.0
            z_x = 0
            f_x = 0 if cfg.mode == "qformat" else None
            x_unsigned = True
            x_bits = 4

        target_lif = _find_target_lif(name, calib.lifs)
        if target_lif is not None:
            lif_c = calib.lifs[target_lif]
            s_y = float(lif_c.scale_u)
            z_y = 0
            f_y = lif_c.frac_bits_u
            y_bits = int(lif_c.u_bits)
        else:
            out_p = calib.outputs[name]
            s_y = float(out_p.scale)
            z_y = int(out_p.zero_point)
            f_y = out_p.frac_bits
            y_bits = int(out_p.bits)

        q_bias, q_bias_raw, has_pad_offset = _compute_bias_and_zp(
            layer_name=name,
            b_fold=layer.bias,
            q_w=qw_res.q_weight,
            s_w=s_w,
            s_x=s_x,
            z_x=z_x,
            op_type=layer.op_type,
            padding=layer.padding,
        )

        # Compute rescale multiplier M = (S_W * S_X) / S_Y
        m_arr = (s_w * s_x) / max(s_y, 1e-30)
        identity_rescale = bool(np.allclose(m_arr, 1.0, rtol=1e-6, atol=1e-9))

        if cfg.mode == "linear":
            m0_list = np.zeros(m_arr.size, dtype=np.int32)
            n_list = np.zeros(m_arr.size, dtype=np.int32)
            for idx, m_val in enumerate(m_arr):
                m0_i, n_i = decompose_multiplier(float(m_val))
                m0_list[idx] = np.int32(m0_i)
                n_list[idx] = np.int32(n_i)
            rescale_m0: np.ndarray | None = m0_list
            rescale_shift_n: np.ndarray | None = n_list
            qformat_shift_k: np.ndarray | None = None
        else:
            assert f_w is not None and f_y is not None
            f_x_val = 0 if f_x is None else int(f_x)
            k_arr = (f_w.astype(np.int32) + f_x_val - int(f_y)).astype(np.int32)
            rescale_m0 = None
            rescale_shift_n = None
            qformat_shift_k = k_arr

        hw_layers[name] = HardwareLayerParams(
            name=name,
            op_type=layer.op_type,
            input_type=layer.input_type,
            granularity=qw_res.granularity,
            bits=qw_res.bits,
            mode=cfg.mode,
            q_weight=qw_res.q_weight,
            s_w=qw_res.scale.astype(np.float32),
            f_w=qw_res.frac_bits.astype(np.int32) if qw_res.frac_bits is not None else None,
            q_bias=q_bias,
            q_bias_raw=q_bias_raw,
            zx=z_x,
            sx=s_x,
            fx=f_x,
            x_unsigned=x_unsigned,
            x_bits=x_bits,
            zy=z_y,
            sy=s_y,
            fy=f_y,
            y_bits=y_bits,
            out_target_lif=target_lif,
            has_padding_zp_offset=has_pad_offset,
            rescale_m=m_arr,
            rescale_m0=rescale_m0,
            rescale_shift_n=rescale_shift_n,
            qformat_shift_k=qformat_shift_k,
            identity_rescale=identity_rescale,
        )

    # Fuse LIF neuron parameters (q_Vth and leak beta)
    hw_lifs: dict[str, HardwareLIFParams] = {}
    _, qmax_u = qrange_signed(cfg.u_bits)
    for lif_name, lif_c in calib.lifs.items():
        q_vth = int(round(lif_c.v_threshold / max(lif_c.scale_u, 1e-30)))
        q_vth = int(min(max(q_vth, 1), qmax_u))
        beta = 1.0 - (1.0 / lif_c.tau)  # tau=2.0 -> beta=0.5
        input_shift_k = int(round(-math.log2(1.0 / lif_c.tau))) if lif_c.tau > 0 else 1

        if cfg.beta_mode == "pow2":
            # beta = 1 - 2^(-k_beta); for beta = 0.5 -> k_beta = 1 (exact!)
            k_beta = max(1, int(round(-math.log2(max(1.0 - beta, 1e-12)))))
            q_beta = None
            beta_fixed_bits = None
        else:
            k_beta = None
            beta_fixed_bits = int(cfg.beta_fixed_bits)
            q_beta = int(round(beta * (1 << beta_fixed_bits)))

        hw_lifs[lif_name] = HardwareLIFParams(
            name=lif_name,
            u_bits=lif_c.u_bits,
            scale_u=lif_c.scale_u,
            frac_bits_u=lif_c.frac_bits_u,
            q_vth=q_vth,
            beta_mode=cfg.beta_mode,
            beta=float(beta),
            k_beta=k_beta,
            q_beta=q_beta,
            beta_fixed_bits=beta_fixed_bits,
            input_shift_k=input_shift_k,
            su_eq_sw_applied=lif_c.su_eq_sw_applied,
        )

    return HardwareParameterSet(layers=hw_layers, lifs=hw_lifs, prompts=q_prompts)


def save_hardware_report(hw: HardwareParameterSet, report_dir: Path) -> Path:
    """Write Step 4 hardware parameter summary to reports/step4_hardware.json."""
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "step4_hardware.json"

    payload = {
        "layers": {
            name: {
                "op_type": lp.op_type,
                "input_type": lp.input_type,
                "granularity": lp.granularity,
                "bits": lp.bits,
                "mode": lp.mode,
                "zx": lp.zx,
                "sx": lp.sx,
                "fx": lp.fx,
                "zy": lp.zy,
                "sy": lp.sy,
                "fy": lp.fy,
                "out_target_lif": lp.out_target_lif,
                "has_padding_zp_offset": lp.has_padding_zp_offset,
                "identity_rescale": lp.identity_rescale,
                "rescale_m_min": float(lp.rescale_m.min()),
                "rescale_m_max": float(lp.rescale_m.max()),
                "rescale_m0_first": int(lp.rescale_m0[0]) if lp.rescale_m0 is not None else None,
                "rescale_shift_n_first": int(lp.rescale_shift_n[0]) if lp.rescale_shift_n is not None else None,
                "qformat_shift_k_first": int(lp.qformat_shift_k[0]) if lp.qformat_shift_k is not None else None,
            }
            for name, lp in hw.layers.items()
        },
        "lifs": {
            name: {
                "u_bits": l.u_bits,
                "scale_u": l.scale_u,
                "frac_bits_u": l.frac_bits_u,
                "q_vth": l.q_vth,
                "beta_mode": l.beta_mode,
                "beta": l.beta,
                "k_beta": l.k_beta,
                "q_beta": l.q_beta,
                "input_shift_k": l.input_shift_k,
                "su_eq_sw_applied": l.su_eq_sw_applied,
            }
            for name, l in hw.lifs.items()
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
