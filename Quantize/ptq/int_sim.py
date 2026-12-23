"""Step 5a: Hardware-faithful integer simulation & validation against FP32 on Raf-df."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepLIFNode

from .config import PTQConfig
from .hardware_params import HardwareLIFParams, HardwareLayerParams, HardwareParameterSet
from .io import two_pass_forward_fp32
from .quant_math import qrange_signed, qrange_unsigned


def _round_shift_right_signed(x: torch.Tensor, shift: torch.Tensor | int) -> torch.Tensor:
    """Round-to-nearest-half-away/up arithmetic right shift for signed int64 tensors.

    For shift > 0: computes floor((x + 2^(shift - 1)) / 2^shift).
    For shift < 0: computes x * 2^(-shift).
    For shift == 0: returns x unchanged.
    """
    if isinstance(shift, int):
        if shift == 0:
            return x
        if shift > 0:
            half = 1 << (shift - 1)
            return torch.div(x + half, 1 << shift, rounding_mode="floor")
        return x << (-shift)

    # Tensor shift (per-channel)
    out = x.clone()
    pos_mask = shift > 0
    neg_mask = shift < 0
    if pos_mask.any():
        sh = shift.clamp_min(1)
        half = torch.bitwise_left_shift(torch.ones_like(sh), sh - 1)
        denom = torch.bitwise_left_shift(torch.ones_like(sh), sh)
        rounded = torch.div(x + half, denom, rounding_mode="floor")
        out = torch.where(pos_mask, rounded, out)
    if neg_mask.any():
        lsh = (-shift).clamp_min(0)
        out = torch.where(neg_mask, torch.bitwise_left_shift(x, lsh), out)
    return out


class QuantConvLinear(nn.Module):
    """Integer-simulated Conv2d / Conv1d / Linear layer matching hardware MAC + rescale."""

    def __init__(self, orig: nn.Module, hp: HardwareLayerParams) -> None:
        super().__init__()
        self.layer_name = hp.name
        self.op_type = hp.op_type
        self.input_type = hp.input_type
        self.mode = hp.mode
        self.zx = int(hp.zx)
        self.sx = float(hp.sx)
        self.x_unsigned = bool(hp.x_unsigned)
        self.x_bits = int(hp.x_bits)
        self.zy = int(hp.zy)
        self.sy = float(hp.sy)
        self.y_bits = int(hp.y_bits)
        self.out_is_lif = hp.out_target_lif is not None
        self.has_padding_zp_offset = bool(hp.has_padding_zp_offset)
        self.identity_rescale = bool(hp.identity_rescale)

        if isinstance(orig, (nn.Conv2d, nn.Conv1d)):
            self.stride = orig.stride
            self.padding = orig.padding
            self.dilation = orig.dilation
            self.groups = orig.groups
        else:
            self.stride = ()
            self.padding = ()
            self.dilation = ()
            self.groups = 1

        # Store integer weights & bias as float64 buffers only for fast GPU exact-integer conv/linear.
        # Every value is an exact integer within INT8/INT4 / INT32 range.
        self.register_buffer("q_weight_i", torch.from_numpy(hp.q_weight.astype(np.int64)))
        self.register_buffer("q_bias_i", torch.from_numpy(hp.q_bias.astype(np.int64)))

        if hp.rescale_m0 is not None and hp.rescale_shift_n is not None:
            self.register_buffer("m0_i", torch.from_numpy(hp.rescale_m0.astype(np.int64)))
            self.register_buffer("shift_n_i", torch.from_numpy(hp.rescale_shift_n.astype(np.int64)))
            self.register_buffer("shift_k_i", torch.empty(0, dtype=torch.int64))
        else:
            assert hp.qformat_shift_k is not None
            self.register_buffer("m0_i", torch.empty(0, dtype=torch.int64))
            self.register_buffer("shift_n_i", torch.empty(0, dtype=torch.int64))
            self.register_buffer("shift_k_i", torch.from_numpy(hp.qformat_shift_k.astype(np.int64)))

        self.qmin_x, self.qmax_x = (
            qrange_unsigned(self.x_bits) if self.x_unsigned else qrange_signed(self.x_bits)
        )
        self.qmin_y, self.qmax_y = qrange_signed(self.y_bits)

    def _integer_mac(self, qx: torch.Tensor) -> torch.Tensor:
        """Exact INT32 accumulator output computed via float32 (24-bit exact integer mantissa).

        For INT8/INT4 weights (|qW| <= 127) and spikes/uint8 inputs, every layer's
        dot-product sum in SpiLiFormer is strictly < 10^6 << 2^24 = 16,777,216,
        so float32 Conv/Linear is bit-exact and far faster than float64 on CUDA.
        """
        qx_f = qx.to(torch.float32)
        qw_f = self.q_weight_i.to(torch.float32)
        if self.op_type == "Conv2d":
            acc = F.conv2d(qx_f, qw_f, None, self.stride, self.padding, self.dilation, self.groups)
            if self.has_padding_zp_offset and self.zx != 0:
                ones = torch.ones_like(qx_f[:1])
                zp_conv = F.conv2d(
                    ones * float(self.zx), qw_f, None, self.stride, self.padding, self.dilation, self.groups
                )
                acc = acc - zp_conv
            bias_view = self.q_bias_i.to(torch.float32).view(1, -1, 1, 1)
        elif self.op_type == "Conv1d":
            acc = F.conv1d(qx_f, qw_f, None, self.stride, self.padding, self.dilation, self.groups)
            if self.has_padding_zp_offset and self.zx != 0:
                ones = torch.ones_like(qx_f[:1])
                zp_conv = F.conv1d(
                    ones * float(self.zx), qw_f, None, self.stride, self.padding, self.dilation, self.groups
                )
                acc = acc - zp_conv
            bias_view = self.q_bias_i.to(torch.float32).view(1, -1, 1)
        else:
            acc = F.linear(qx_f, qw_f, None)
            bias_view = self.q_bias_i.to(torch.float32).view(1, -1)

        return torch.round(acc).to(torch.int64) + bias_view.to(torch.int64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_type == "continuous":
            qx = torch.clamp(torch.round(x.to(torch.float64) / self.sx) + self.zx, self.qmin_x, self.qmax_x)
        else:
            # SNN spike / residual-spike input: already exact integer with S_X=1, Z_X=0
            qx = torch.round(x.to(torch.float64))

        acc = self._integer_mac(qx)

        if self.identity_rescale:
            q_out = acc + self.zy
        elif self.mode == "linear":
            if self.op_type == "Conv2d":
                shape = (1, -1, 1, 1)
            elif self.op_type == "Conv1d":
                shape = (1, -1, 1)
            else:
                shape = (1, -1)
            m0 = self.m0_i.view(*shape) if self.m0_i.numel() > 1 else int(self.m0_i[0].item())
            total_shift = (
                (31 + self.shift_n_i).view(*shape)
                if self.shift_n_i.numel() > 1
                else int(31 + self.shift_n_i[0].item())
            )
            prod = acc * m0
            q_out = _round_shift_right_signed(prod, total_shift) + self.zy
        else:
            if self.op_type == "Conv2d":
                shape = (1, -1, 1, 1)
            elif self.op_type == "Conv1d":
                shape = (1, -1, 1)
            else:
                shape = (1, -1)
            shift_k = (
                self.shift_k_i.view(*shape)
                if self.shift_k_i.numel() > 1
                else int(self.shift_k_i[0].item())
            )
            q_out = _round_shift_right_signed(acc, shift_k) + self.zy

        q_out = torch.clamp(q_out, self.qmin_y, self.qmax_y)
        # Dequantize to float32 ONLY at the simulation interface so downstream
        # MaxPool2d / QuantLIF / head consumers can share standard tensor shapes.
        return ((q_out - self.zy).to(torch.float32)) * self.sy


class QuantLIFNode(nn.Module):
    """Hardware-faithful INT12/INT16 MultiStepLIFNode simulation."""

    def __init__(self, lp: HardwareLIFParams) -> None:
        super().__init__()
        self.lif_name = lp.name
        self.u_bits = int(lp.u_bits)
        self.scale_u = float(lp.scale_u)
        self.q_vth = int(lp.q_vth)
        self.beta_mode = lp.beta_mode
        self.k_beta = int(lp.k_beta) if lp.k_beta is not None else 1
        self.q_beta = int(lp.q_beta) if lp.q_beta is not None else 0
        self.beta_fixed_bits = int(lp.beta_fixed_bits) if lp.beta_fixed_bits is not None else 8
        self.input_shift_k = int(lp.input_shift_k)
        self.qmin_u, self.qmax_u = qrange_signed(self.u_bits)
        self.v: torch.Tensor | None = None

    def reset(self) -> None:
        self.v = None

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq has shape [T, B, ...] and contains exact multiples of scale_u.
        T = x_seq.shape[0]
        q_v = (
            torch.zeros(x_seq.shape[1:], dtype=torch.int64, device=x_seq.device)
            if self.v is None
            else self.v
        )
        spikes = torch.zeros_like(x_seq)

        for t in range(T):
            q_i = torch.round(x_seq[t].to(torch.float64) / self.scale_u).to(torch.int64)
            q_i = torch.clamp(q_i, self.qmin_u, self.qmax_u)

            if self.beta_mode == "pow2":
                # Exact shift-and-subtract leak: qU - (qU >> k_beta)
                leaked = q_v - _round_shift_right_signed(q_v, self.k_beta)
                input_term = _round_shift_right_signed(q_i, self.input_shift_k)
                q_v = leaked + input_term
            else:
                leaked = _round_shift_right_signed(q_v * self.q_beta, self.beta_fixed_bits)
                input_term = _round_shift_right_signed(q_i, self.input_shift_k)
                q_v = leaked + input_term

            q_v = torch.clamp(q_v, self.qmin_u, self.qmax_u)
            s = q_v >= self.q_vth
            spikes[t] = s.to(x_seq.dtype)
            # Hard reset to v_reset = 0
            q_v = torch.where(s, torch.zeros_like(q_v), q_v)

        self.v = q_v
        return spikes


def _set_attr(root: nn.Module, dotted: str, mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], mod)


def reset_quant_model(model: nn.Module) -> None:
    functional.reset_net(model)
    for m in model.modules():
        if isinstance(m, QuantLIFNode):
            m.reset()


def build_quant_sim_model(
    folded_fp32_model: nn.Module,
    hw: HardwareParameterSet,
) -> nn.Module:
    """Clone the BN-folded FP32 model and replace Conv/Linear, LIF, and prompts with integer sims."""
    sim = copy.deepcopy(folded_fp32_model).eval()

    # Replace Conv1d/Conv2d/Linear with QuantConvLinear
    module_map = dict(sim.named_modules())
    for name, hp in hw.layers.items():
        if name in module_map:
            _set_attr(sim, name, QuantConvLinear(module_map[name], hp))

    # Replace MultiStepLIFNode with QuantLIFNode
    for name, lp in hw.lifs.items():
        if name in module_map:
            _set_attr(sim, name, QuantLIFNode(lp))

    # Replace prompt vectors with dequantized quantized prompts
    with torch.no_grad():
        for pname, p_res in hw.prompts.items():
            deq = (p_res.q_weight.astype(np.float32) * float(p_res.scale[0]))
            attr = pname.removeprefix("model.")
            param = getattr(sim, attr, None)
            if param is not None:
                param.copy_(torch.from_numpy(deq).to(param.device, dtype=param.dtype))

    return sim


@dataclass
class ValidationMetrics:
    """Unified accuracy & fidelity metrics for the full SpiLiFormer model."""

    samples: int
    fp32_acc1: float
    ptq_acc1: float
    drop_acc1: float
    agreement: float
    cosine_sim: float
    mse: float
    max_abs_diff: float
    recommend_qat: bool


@torch.no_grad()
def evaluate_fp32_vs_ptq(
    fp32_model: nn.Module,
    ptq_model: nn.Module,
    loader: Any,
    cfg: PTQConfig,
) -> ValidationMetrics:
    """Evaluate unified FP32 vs integer-simulated PTQ SpiLiFormer on the target split."""
    device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")
    fp32_model = fp32_model.to(device).eval()
    ptq_model = ptq_model.to(device).eval()

    total = 0
    fp32_correct = 0
    ptq_correct = 0
    agree = 0
    cos_sum = 0.0
    mse_sum = 0.0
    max_diff = 0.0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        bsz = int(images.shape[0])

        # Internal two-step feedback forward produces the model's single output logits.
        _, fp_logits = two_pass_forward_fp32(fp32_model, images)

        reset_quant_model(ptq_model)
        _, fb, inter = ptq_model(images)
        reset_quant_model(ptq_model)
        q_logits = ptq_model(inter, second_forward=fb)
        reset_quant_model(ptq_model)

        fp_pred = fp_logits.argmax(1)
        q_pred = q_logits.argmax(1)

        fp32_correct += int((fp_pred == targets).sum().item())
        ptq_correct += int((q_pred == targets).sum().item())
        agree += int((q_pred == fp_pred).sum().item())

        cos_sum += float(F.cosine_similarity(fp_logits.float(), q_logits.float(), dim=1).sum().item())
        mse_sum += float(((fp_logits.float() - q_logits.float()) ** 2).mean(dim=1).sum().item())
        max_diff = max(max_diff, float((fp_logits.float() - q_logits.float()).abs().max().item()))
        total += bsz

    if total == 0:
        raise ValueError("Empty validation loader.")

    fp32_acc1 = 100.0 * fp32_correct / total
    ptq_acc1 = 100.0 * ptq_correct / total
    drop = fp32_acc1 - ptq_acc1

    return ValidationMetrics(
        samples=total,
        fp32_acc1=round(fp32_acc1, 4),
        ptq_acc1=round(ptq_acc1, 4),
        drop_acc1=round(drop, 4),
        agreement=round(100.0 * agree / total, 4),
        cosine_sim=round(cos_sum / total, 6),
        mse=mse_sum / total,
        max_abs_diff=max_diff,
        recommend_qat=(drop > cfg.accuracy_drop_threshold),
    )


def save_validation_report(metrics: ValidationMetrics, report_dir: Path) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "step5_validation.json"
    path.write_text(json.dumps(asdict(metrics), indent=2), encoding="utf-8")
    return path
