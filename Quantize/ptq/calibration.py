"""Step 3: Calibration for continuous activations (X, Y) and SNN membrane potentials (U_pre[t])."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepLIFNode

from .config import CONTINUOUS_INPUT_LAYERS, LOGIT_OUTPUT_LAYERS, PTQConfig
from .io import two_pass_forward_fp32
from .quant_math import (
    find_asymmetric_bounds_from_hist,
    find_symmetric_alpha_from_hist,
    qformat_from_scale,
    qrange_signed,
)
from .weight_quant import QuantizedWeightResult


class RunningHistogramObserver:
    """Memory-efficient running min/max and histogram observer over multiple batches."""

    def __init__(self, num_bins: int = 2048) -> None:
        self.num_bins = num_bins
        self.obs_min: float = float("inf")
        self.obs_max: float = float("-inf")
        self.batch_mins: list[float] = []
        self.batch_maxs: list[float] = []
        self.samples: int = 0
        self.integer_only: bool = True
        self._buf: list[np.ndarray] = []
        self._buf_elements: int = 0
        self._max_buf_elements: int = 250_000
        self.hist: np.ndarray | None = None
        self.bin_edges: np.ndarray | None = None

    def update(self, tensor: torch.Tensor) -> None:
        t = tensor.detach()
        if t.numel() == 0:
            return
        cur_min = float(t.min().item())
        cur_max = float(t.max().item())
        self.batch_mins.append(cur_min)
        self.batch_maxs.append(cur_max)
        self.obs_min = min(self.obs_min, cur_min)
        self.obs_max = max(self.obs_max, cur_max)
        self.samples += int(t.numel())

        # Subsample on device before moving to CPU so no full-tensor view is retained.
        flat = t.reshape(-1)
        n = int(flat.numel())
        if n > 50_000:
            step = max(1, n // 50_000)
            flat = flat[::step]
        arr = flat.float().cpu().numpy().copy()

        if self.hist is None:
            self._buf.append(arr)
            self._buf_elements += int(arr.size)
            if self._buf_elements >= self._max_buf_elements:
                self._flush_initial_hist()
        else:
            self._add_to_existing_hist(arr)

    def _flush_initial_hist(self) -> None:
        if not self._buf:
            return
        all_vals = np.concatenate(self._buf)
        self._buf.clear()
        self._buf_elements = 0
        lo = min(self.obs_min, float(all_vals.min()))
        hi = max(self.obs_max, float(all_vals.max()))
        if hi <= lo:
            hi = lo + 1e-6
        # Slight headroom for future batches
        pad = 0.05 * (hi - lo)
        lo_p = 0.0 if lo >= 0.0 else lo - pad
        hi_p = hi + pad
        self.hist, self.bin_edges = np.histogram(all_vals, bins=self.num_bins, range=(lo_p, hi_p))
        self.hist = self.hist.astype(np.float64)

    def _add_to_existing_hist(self, arr: np.ndarray) -> None:
        assert self.hist is not None and self.bin_edges is not None
        lo = float(self.bin_edges[0])
        hi = float(self.bin_edges[-1])
        cur_lo = float(arr.min())
        cur_hi = float(arr.max())
        if cur_lo < lo or cur_hi > hi:
            new_lo = min(lo, cur_lo)
            new_hi = max(hi, cur_hi)
            if new_hi <= new_lo:
                new_hi = new_lo + 1e-6
            new_edges = np.linspace(new_lo, new_hi, self.num_bins + 1)
            old_centers = 0.5 * (self.bin_edges[:-1] + self.bin_edges[1:])
            new_hist = np.zeros(self.num_bins, dtype=np.float64)
            idx = np.clip(np.searchsorted(new_edges, old_centers, side="right") - 1, 0, self.num_bins - 1)
            np.add.at(new_hist, idx, self.hist)
            self.hist = new_hist
            self.bin_edges = new_edges
        add_hist, _ = np.histogram(arr, bins=self.bin_edges)
        self.hist += add_hist.astype(np.float64)

    def finalize(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        if self.hist is None:
            self._flush_initial_hist()
        if self.hist is None or self.bin_edges is None:
            return np.zeros(1, dtype=np.float64), np.array([0.0, 1.0]), 0.0, 1.0
        return self.hist, self.bin_edges, self.obs_min, self.obs_max


@dataclass
class ActivationQuantParams:
    """Quantization parameters for a continuous input/output tensor."""

    name: str
    role: str  # "input" | "output"
    symmetric: bool
    unsigned: bool
    bits: int
    scale: float
    zero_point: int
    frac_bits: int | None
    r_min: float
    r_max: float
    obs_min: float
    obs_max: float
    diagnostics: dict[str, Any]


@dataclass
class LIFCalibrationParams:
    """Calibration parameters for a single MultiStepLIFNode's membrane potential U_pre[t]."""

    name: str
    v_threshold: float
    tau: float
    u_bits: int
    scale_u: float
    frac_bits_u: int | None
    zero_point_u: int  # always 0 (symmetric)
    abs_max_u: float
    alpha_u: float
    su_eq_sw_applied: bool
    upstream_layer: str | None
    diagnostics: dict[str, Any]


@dataclass
class CalibrationResult:
    """Full Step 3 output for continuous layers and all 36 LIF nodes."""

    inputs: dict[str, ActivationQuantParams]
    outputs: dict[str, ActivationQuantParams]
    lifs: dict[str, LIFCalibrationParams]


def _upstream_layer_for_lif(lif_name: str, layer_names: set[str]) -> str | None:
    """Map a LIF module path to its immediate upstream Conv/Linear layer name."""
    if lif_name.endswith(".attn_lif"):
        return None
    if not lif_name.endswith("_lif"):
        return None
    stem = lif_name[:-4]
    for suffix in ("_conv", "_linear"):
        cand = stem + suffix
        if cand in layer_names:
            return cand
    return None


def _select_attn_lif_scale(
    lif_name: str,
    abs_max_u: float,
    qmax_u: int,
    u_bits: int,
) -> tuple[float, int, float, dict[str, Any]]:
    """Choose the largest dyadic scale 2^(-f_U) that keeps 20%+ INT16/INT12 headroom."""
    min_f = 4 if ".tssa." in lif_name else 6
    max_f = 10 if u_bits >= 16 else 7
    chosen_f = min_f
    for f_u in range(max_f, min_f - 1, -1):
        if abs_max_u * (1 << f_u) <= 0.8 * qmax_u:
            chosen_f = f_u
            break
    scale_u = 2.0 ** (-chosen_f)
    alpha_u = float(qmax_u) * scale_u
    diag_u: dict[str, Any] = {
        "exact_dyadic_attn_scale": scale_u,
        "frac_bits_u": chosen_f,
        "abs_max": abs_max_u,
    }
    return scale_u, chosen_f, alpha_u, diag_u


def _calibrate_single_lif(
    lif_name: str,
    hist: np.ndarray,
    edges: np.ndarray,
    r_min_obs: float,
    r_max_obs: float,
    v_th: float,
    tau: float,
    q_weights: dict[str, QuantizedWeightResult],
    cfg: PTQConfig,
    layer_names: set[str] | None = None,
) -> LIFCalibrationParams:
    """Compute calibrated scale_u, frac_bits_u, and diagnostics for a single LIF node."""
    names = layer_names if layer_names is not None else set(q_weights.keys())
    _, qmax_u = qrange_signed(cfg.u_bits)
    abs_max_u = max(abs(r_min_obs), abs(r_max_obs), v_th)
    upstream = _upstream_layer_for_lif(lif_name, names)

    # Notice attn_lif inputs are exact integers (FF: q1-q2) or multiples of 0.125 (FB: q@(k^T@v)*0.125).
    if lif_name.endswith(".attn_lif"):
        scale_u, f_bits_u, alpha_u, diag_u = _select_attn_lif_scale(
            lif_name=lif_name,
            abs_max_u=abs_max_u,
            qmax_u=qmax_u,
            u_bits=cfg.u_bits,
        )
        su_eq_sw_applied = False
    else:
        su_eq_sw_applied = False
        if (
            cfg.su_eq_sw
            and upstream is not None
            and upstream in q_weights
            and q_weights[upstream].granularity == "per_tensor"
            and upstream not in CONTINUOUS_INPUT_LAYERS
        ):
            sw = float(q_weights[upstream].scale[0])
            pow2_ok = (not cfg.lif_pow2_scale) or (q_weights[upstream].frac_bits is not None)
            vth_ok = sw > 0 and (v_th / sw) >= (1 << cfg.lif_min_vth_bits)
            # Hardware trick: set S_U = S_W if q_U register can hold |U|_max / S_W without overflow
            # and threshold resolution stays at or above 2^lif_min_vth_bits.
            if sw > 0 and (abs_max_u / sw) <= qmax_u and vth_ok and pow2_ok:
                scale_u = sw
                f_bits_u = (
                    int(q_weights[upstream].frac_bits[0])
                    if q_weights[upstream].frac_bits is not None
                    else None
                )
                alpha_u = abs_max_u
                diag_u = {
                    "su_eq_sw": True,
                    "abs_max": abs_max_u,
                    "required_q_max": float(abs_max_u / sw),
                }
                su_eq_sw_applied = True

        if not su_eq_sw_applied:
            alpha_u, diag_u = find_symmetric_alpha_from_hist(
                hist,
                edges,
                abs_max_u,
                bits=cfg.u_bits,
                method=cfg.act_outlier_method,
                percentile=cfg.percentile,
                outlier_ratio_threshold=cfg.outlier_ratio_threshold,
                mode=cfg.mode,
            )
            # Always ensure V_th fits inside q_U range with headroom
            alpha_u = max(alpha_u, v_th * 2.0)
            raw_scale_u = alpha_u / qmax_u
            if cfg.mode == "qformat" or cfg.lif_pow2_scale:
                scale_u, f_bits_u = qformat_from_scale(raw_scale_u, floor_only=True)
            else:
                scale_u, f_bits_u = raw_scale_u, None

    peak_q_u_abs = float(abs_max_u / max(scale_u, 1e-30))
    diag_u["peak_q_u_abs"] = peak_q_u_abs
    diag_u["qmax_u"] = int(qmax_u)
    diag_u["headroom_pct"] = round(100.0 * (1.0 - peak_q_u_abs / max(qmax_u, 1)), 2)
    diag_u["would_clamp_peak"] = bool(peak_q_u_abs > qmax_u)

    return LIFCalibrationParams(
        name=lif_name,
        v_threshold=v_th,
        tau=tau,
        u_bits=cfg.u_bits,
        scale_u=float(scale_u),
        frac_bits_u=f_bits_u,
        zero_point_u=0,
        abs_max_u=float(abs_max_u),
        alpha_u=float(alpha_u),
        su_eq_sw_applied=su_eq_sw_applied,
        upstream_layer=upstream,
        diagnostics=diag_u,
    )


@torch.no_grad()
def run_calibration(
    folded_model: nn.Module,
    loader: Any,
    q_weights: dict[str, QuantizedWeightResult],
    cfg: PTQConfig,
) -> CalibrationResult:
    """Run two-pass calibration forward pass and compute S_X/Z_X, S_Y/Z_Y, and S_U."""
    device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")
    folded_model = folded_model.to(device).eval()

    in_obs: dict[str, RunningHistogramObserver] = {
        name: RunningHistogramObserver() for name in CONTINUOUS_INPUT_LAYERS
    }
    out_obs: dict[str, RunningHistogramObserver] = {
        name: RunningHistogramObserver() for name in LOGIT_OUTPUT_LAYERS
    }
    lif_obs: dict[str, RunningHistogramObserver] = {}

    handles: list[Any] = []
    module_map = dict(folded_model.named_modules())

    for name in CONTINUOUS_INPUT_LAYERS:
        mod = module_map[name]

        def _make_in_hook(layer_name: str):
            def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                if inp and isinstance(inp[0], torch.Tensor):
                    in_obs[layer_name].update(inp[0])
            return _hook

        handles.append(mod.register_forward_pre_hook(_make_in_hook(name)))

    for name in LOGIT_OUTPUT_LAYERS:
        mod = module_map[name]

        def _make_out_hook(layer_name: str):
            def _hook(_m: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                if isinstance(out, torch.Tensor):
                    out_obs[layer_name].update(out)
            return _hook

        handles.append(mod.register_forward_hook(_make_out_hook(name)))

    lif_meta: dict[str, tuple[float, float]] = {}
    for name, mod in folded_model.named_modules():
        if isinstance(mod, MultiStepLIFNode):
            lif_obs[name] = RunningHistogramObserver()
            lif_meta[name] = (float(mod.v_threshold), float(mod.tau))

            def _make_lif_hook(lif_name: str):
                def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                    if inp and isinstance(inp[0], torch.Tensor):
                        lif_obs[lif_name].update(inp[0])
                return _hook

            handles.append(mod.register_forward_pre_hook(_make_lif_hook(name)))

    try:
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            two_pass_forward_fp32(folded_model, images)
    finally:
        for h in handles:
            h.remove()
        functional.reset_net(folded_model)

    # Quantize continuous layer inputs (X).
    in_params: dict[str, ActivationQuantParams] = {}
    for name, obs in in_obs.items():
        hist, edges, r_min_obs, r_max_obs = obs.finalize()
        is_non_neg = r_min_obs >= -1e-6
        is_sym_centered = (not is_non_neg) and (
            abs(r_max_obs + r_min_obs) / max(r_max_obs - r_min_obs, 1e-12) < 0.25
        )
        if is_sym_centered:
            abs_max = max(abs(r_min_obs), abs(r_max_obs))
            alpha, diag = find_symmetric_alpha_from_hist(
                hist,
                edges,
                abs_max,
                bits=cfg.bits,
                method=cfg.act_outlier_method,
                percentile=cfg.percentile,
                outlier_ratio_threshold=cfg.outlier_ratio_threshold,
                mode=cfg.mode,
            )
            _, qmax = qrange_signed(cfg.bits)
            raw_scale = alpha / qmax if alpha > 0 else 1.0
            if cfg.mode == "qformat":
                scale, f_bits = qformat_from_scale(raw_scale, floor_only=True)
            else:
                scale, f_bits = raw_scale, None
            in_params[name] = ActivationQuantParams(
                name=name,
                role="input",
                symmetric=True,
                unsigned=False,
                bits=cfg.bits,
                scale=float(scale),
                zero_point=0,
                frac_bits=f_bits,
                r_min=-float(alpha),
                r_max=float(alpha),
                obs_min=float(r_min_obs),
                obs_max=float(r_max_obs),
                diagnostics=diag,
            )
        else:
            r_min, r_max, scale, zp, diag = find_asymmetric_bounds_from_hist(
                hist,
                edges,
                r_min_obs,
                r_max_obs,
                bits=cfg.bits,
                method=cfg.act_outlier_method,
                percentile=cfg.percentile,
                unsigned=True,
                mode=cfg.mode,
            )
            in_params[name] = ActivationQuantParams(
                name=name,
                role="input",
                symmetric=False,
                unsigned=True,
                bits=cfg.bits,
                scale=float(scale),
                zero_point=int(zp),
                frac_bits=int(diag["frac_bits"]) if "frac_bits" in diag else None,
                r_min=float(r_min),
                r_max=float(r_max),
                obs_min=float(r_min_obs),
                obs_max=float(r_max_obs),
                diagnostics=diag,
            )

    # Quantize continuous output (`head` logits).
    out_params: dict[str, ActivationQuantParams] = {}
    for name, obs in out_obs.items():
        hist, edges, r_min_obs, r_max_obs = obs.finalize()
        r_min, r_max, scale, zp, diag = find_asymmetric_bounds_from_hist(
            hist,
            edges,
            r_min_obs,
            r_max_obs,
            bits=max(cfg.bits, 8),  # logits keep at least 8-bit precision
            method=cfg.act_outlier_method,
            percentile=cfg.percentile,
            unsigned=False,
            mode=cfg.mode,
        )
        out_params[name] = ActivationQuantParams(
            name=name,
            role="output",
            symmetric=False,
            unsigned=False,
            bits=max(cfg.bits, 8),
            scale=float(scale),
            zero_point=int(zp),
            frac_bits=int(diag["frac_bits"]) if "frac_bits" in diag else None,
            r_min=float(r_min),
            r_max=float(r_max),
            obs_min=float(r_min_obs),
            obs_max=float(r_max_obs),
            diagnostics=diag,
        )

    # Calibrate membrane potential U_pre[t] for all 36 MultiStepLIFNodes.
    # For tau=2.0, v_reset=0.0, decay_input=True, U_pre[t] is typically symmetric around 0
    # and bounded by roughly max(|I[t]|, V_th).
    layer_names = set(q_weights.keys())
    lif_params: dict[str, LIFCalibrationParams] = {}

    for lif_name, obs in lif_obs.items():
        hist, edges, r_min_obs, r_max_obs = obs.finalize()
        v_th, tau = lif_meta[lif_name]
        lif_params[lif_name] = _calibrate_single_lif(
            lif_name=lif_name,
            hist=hist,
            edges=edges,
            r_min_obs=r_min_obs,
            r_max_obs=r_max_obs,
            v_th=v_th,
            tau=tau,
            q_weights=q_weights,
            cfg=cfg,
            layer_names=layer_names,
        )

    return CalibrationResult(inputs=in_params, outputs=out_params, lifs=lif_params)


def save_calibration_report(calib: CalibrationResult, report_dir: Path) -> Path:
    """Save Step 3 calibration report to reports/step3_calibration.json."""
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "step3_calibration.json"

    def _act(a: ActivationQuantParams) -> dict[str, Any]:
        return {
            "name": a.name,
            "role": a.role,
            "symmetric": a.symmetric,
            "unsigned": a.unsigned,
            "bits": a.bits,
            "scale": a.scale,
            "zero_point": a.zero_point,
            "frac_bits": a.frac_bits,
            "r_min": a.r_min,
            "r_max": a.r_max,
            "obs_min": a.obs_min,
            "obs_max": a.obs_max,
            "diagnostics": a.diagnostics,
        }

    def _lif(l: LIFCalibrationParams) -> dict[str, Any]:
        return {
            "name": l.name,
            "v_threshold": l.v_threshold,
            "tau": l.tau,
            "u_bits": l.u_bits,
            "scale_u": l.scale_u,
            "frac_bits_u": l.frac_bits_u,
            "zero_point_u": l.zero_point_u,
            "abs_max_u": l.abs_max_u,
            "alpha_u": l.alpha_u,
            "su_eq_sw_applied": l.su_eq_sw_applied,
            "upstream_layer": l.upstream_layer,
            "diagnostics": l.diagnostics,
        }

    payload = {
        "inputs": {k: _act(v) for k, v in calib.inputs.items()},
        "outputs": {k: _act(v) for k, v in calib.outputs.items()},
        "lifs": {k: _lif(v) for k, v in calib.lifs.items()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
