"""Step 5b: Export integer-only deployment package (no FP32 weights retained).

Also writes human-readable .txt inspection files matching params/<name>/info.txt
format with full quantization parameter metadata for every tensor.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import ActivationQuantParams, CalibrationResult
from .config import PTQConfig
from .hardware_params import HardwareLIFParams, HardwareLayerParams, HardwareParameterSet
from .int_sim import ValidationMetrics


def size_breakdown(num_bytes: int) -> dict[str, float | int]:
    """Return exact bytes plus binary KB (1024 B) and MB (1024^2 B)."""
    return {
        "bytes": int(num_bytes),
        "kb": round(num_bytes / 1024.0, 2),
        "mb": round(num_bytes / (1024.0 * 1024.0), 4),
    }


def format_size(num_bytes: int) -> str:
    kb = num_bytes / 1024.0
    mb = num_bytes / (1024.0 * 1024.0)
    return f"{mb:.4f} MB ({kb:.2f} KB, {num_bytes:,} B)"


def pack_int4(values: np.ndarray) -> bytes:
    """Pack signed INT4 values [-8, 7] into bytes (two values per byte, low nibble first)."""
    flat = np.clip(values.astype(np.int8).ravel(), -8, 7)
    unsigned = (flat & 0x0F).astype(np.uint8)
    if unsigned.size % 2 == 1:
        unsigned = np.concatenate([unsigned, np.zeros(1, dtype=np.uint8)])
    packed = (unsigned[0::2] | (unsigned[1::2] << 4)).astype(np.uint8)
    return packed.tobytes()


def unpack_int4(raw: bytes, num_elements: int) -> np.ndarray:
    """Unpack two's-complement INT4 bytes back to int8 array of length num_elements."""
    packed = np.frombuffer(raw, dtype=np.uint8)
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    inter = np.empty(packed.size * 2, dtype=np.uint8)
    inter[0::2] = lo
    inter[1::2] = hi
    inter = inter[:num_elements]
    signed = np.where(inter >= 8, inter.astype(np.int8) - 16, inter.astype(np.int8))
    return signed


def _values_as_text(array: np.ndarray) -> str:
    """Render every element in the exact format used by utils/params_export.py."""
    return np.array2string(
        np.asarray(array),
        threshold=np.inf,
        max_line_width=120,
        separator=", ",
        suppress_small=False,
    )


def _format_array_param(arr: np.ndarray) -> str:
    if arr.size == 1:
        return repr(arr.item())
    return np.array2string(
        arr.ravel(),
        threshold=np.inf,
        max_line_width=120,
        separator=", ",
        suppress_small=False,
    )


def _write_tensor_txt(
    path: Path,
    name: str,
    array: np.ndarray,
    datatype: str,
    quant_meta: dict[str, Any],
) -> int:
    """Write a companion .txt file matching params/<name>/info.txt + Quantization Parameters."""
    count = int(array.size)
    smallest = f"{array.min().item()}" if count else "N/A (empty tensor)"
    biggest = f"{array.max().item()}" if count else "N/A (empty tensor)"
    meta_lines = [f"  {k}: {v}" for k, v in quant_meta.items()]
    text = (
        f"Name: {name}\n"
        f"Shape: {tuple(int(s) for s in array.shape)}\n"
        f"Number of parameters: {count}\n"
        f"Smallest parameter: {smallest}\n"
        f"Biggest parameter: {biggest}\n"
        f"Datatype: {datatype}\n"
        f"Quantization Parameters:\n"
        + "\n".join(meta_lines)
        + "\n\nValues:\n"
        + f"{_values_as_text(array)}\n"
    )
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return len(raw)


def _write_activation_txt(
    path: Path,
    lp: HardwareLayerParams,
    in_act: ActivationQuantParams | None,
    out_act: ActivationQuantParams | None,
    target_lif: HardwareLIFParams | None,
) -> int:
    lines = [
        f"Name: model.{lp.name}.activations",
        f"Op type: {lp.op_type}",
        f"Input type: {lp.input_type}",
        f"Mode: {lp.mode}",
        "",
        "Input Activation Parameters:",
    ]
    if in_act is not None:
        lines.extend(
            [
                f"  bits: {in_act.bits}",
                f"  unsigned: {in_act.unsigned}",
                f"  symmetric: {in_act.symmetric}",
                f"  scale (S_X): {in_act.scale}",
                f"  zero_point (Z_X): {in_act.zero_point}",
                f"  frac_bits (f_X): {in_act.frac_bits}",
                f"  r_min: {in_act.r_min}",
                f"  r_max: {in_act.r_max}",
                f"  obs_min: {in_act.obs_min}",
                f"  obs_max: {in_act.obs_max}",
            ]
        )
    elif lp.input_type == "continuous":
        lines.extend(
            [
                f"  bits: {lp.x_bits}",
                f"  unsigned: {lp.x_unsigned}",
                f"  scale (S_X): {lp.sx}",
                f"  zero_point (Z_X): {lp.zx}",
                f"  frac_bits (f_X): {lp.fx}",
            ]
        )
    else:
        lines.extend(
            [
                "  note: SNN spike / residual-spike integer input (lossless)",
                "  scale (S_X): 1.0",
                "  zero_point (Z_X): 0",
                "  frac_bits (f_X): 0",
            ]
        )

    lines.extend(["", "Output Activation / Membrane Parameters:"])
    if out_act is not None:
        lines.extend(
            [
                f"  target: logits ({out_act.name})",
                f"  bits: {out_act.bits}",
                f"  unsigned: {out_act.unsigned}",
                f"  symmetric: {out_act.symmetric}",
                f"  scale (S_Y): {out_act.scale}",
                f"  zero_point (Z_Y): {out_act.zero_point}",
                f"  frac_bits (f_Y): {out_act.frac_bits}",
                f"  r_min: {out_act.r_min}",
                f"  r_max: {out_act.r_max}",
                f"  obs_min: {out_act.obs_min}",
                f"  obs_max: {out_act.obs_max}",
            ]
        )
    elif target_lif is not None:
        lines.extend(
            [
                f"  target: LIF membrane ({target_lif.name})",
                f"  u_bits: {target_lif.u_bits}",
                f"  scale_u (S_U): {target_lif.scale_u}",
                f"  zero_point (Z_U): 0",
                f"  frac_bits_u (f_U): {target_lif.frac_bits_u}",
                f"  q_vth: {target_lif.q_vth}",
                f"  beta_mode: {target_lif.beta_mode}",
                f"  k_beta: {target_lif.k_beta}",
                f"  q_beta: {target_lif.q_beta}",
                f"  input_shift_k: {target_lif.input_shift_k}",
                f"  su_eq_sw_applied: {target_lif.su_eq_sw_applied}",
            ]
        )
    elif lp.out_target_lif is None:
        lines.extend(
            [
                "  target: continuous output",
                f"  bits: {lp.y_bits}",
                f"  scale (S_Y): {lp.sy}",
                f"  zero_point (Z_Y): {lp.zy}",
                f"  frac_bits (f_Y): {lp.fy}",
            ]
        )
    else:
        lines.append("  target: none")

    raw = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return len(raw)


def _write_lif_txt(path: Path, lifs: dict[str, HardwareLIFParams]) -> int:
    lines = [
        "Name: model.lif_nodes",
        f"Number of LIF nodes: {len(lifs)}",
        "",
    ]
    for name, lp in lifs.items():
        lines.extend(
            [
                f"[{name}]",
                f"  u_bits: {lp.u_bits}",
                f"  scale_u (S_U): {lp.scale_u}",
                f"  frac_bits_u (f_U): {lp.frac_bits_u}",
                f"  q_vth: {lp.q_vth}",
                f"  beta_mode: {lp.beta_mode}",
                f"  beta: {lp.beta}",
                f"  k_beta: {lp.k_beta}",
                f"  q_beta: {lp.q_beta}",
                f"  beta_fixed_bits: {lp.beta_fixed_bits}",
                f"  input_shift_k: {lp.input_shift_k}",
                f"  su_eq_sw_applied: {lp.su_eq_sw_applied}",
                "",
            ]
        )
    raw = ("\n".join(lines)).encode("utf-8")
    path.write_bytes(raw)
    return len(raw)


def _write_q_tensor(path: Path, q_arr: np.ndarray, bits: int) -> int:
    if bits == 8:
        raw = q_arr.astype(np.int8).tobytes(order="C")
    elif bits == 4:
        raw = pack_int4(q_arr)
    else:
        raise ValueError(f"Unsupported export bit-width: {bits}")
    path.write_bytes(raw)
    return len(raw)


def export_quantized_package(
    hw: HardwareParameterSet,
    cfg: PTQConfig,
    calib: CalibrationResult | None = None,
    metrics: ValidationMetrics | None = None,
    clean: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Export lightweight integer-only binaries plus companion FP32-style .txt files."""
    out_dir = cfg.export_subdir()
    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_binary_bytes = 0
    quant_weight_only_bytes = 0
    total_txt_bytes = 0
    orig_fp32_weight_bytes = 0
    layer_manifest: dict[str, Any] = {}

    for name, lp in hw.layers.items():
        ldir = out_dir / name
        ldir.mkdir(parents=True, exist_ok=True)

        w_bytes = _write_q_tensor(ldir / "q_weight.bin", lp.q_weight, lp.bits)
        b_raw = lp.q_bias.astype(np.int32).tobytes(order="C")
        (ldir / "q_bias.bin").write_bytes(b_raw)
        b_bytes = len(b_raw)
        total_binary_bytes += w_bytes + b_bytes
        quant_weight_only_bytes += w_bytes
        orig_fp32_weight_bytes += int(lp.q_weight.size) * 4

        w_dtype_str = "int8" if lp.bits == 8 else "int4 (two's complement, packed 2/byte)"
        w_meta: dict[str, Any] = {
            "mode": lp.mode,
            "bits": lp.bits,
            "granularity": lp.granularity,
            "input_type": lp.input_type,
            "zero_point (Z_W)": 0,
            "scale (S_W)": _format_array_param(lp.s_w),
            "out_target_lif": lp.out_target_lif,
        }
        if lp.f_w is not None:
            w_meta["frac_bits (f_W)"] = _format_array_param(lp.f_w)
        total_txt_bytes += _write_tensor_txt(
            ldir / "q_weight.txt",
            name=f"model.{name}.weight",
            array=lp.q_weight.astype(np.int8),
            datatype=w_dtype_str,
            quant_meta=w_meta,
        )

        s_b = lp.s_w.astype(np.float64) * float(lp.sx)
        b_meta: dict[str, Any] = {
            "mode": lp.mode,
            "bias_scale (S_b = S_W * S_X)": _format_array_param(s_b.astype(np.float32)),
            "bias_zero_point (Z_b)": 0,
            "input_scale (S_X)": lp.sx,
            "input_zero_point (Z_X)": lp.zx,
            "has_padding_zp_offset": lp.has_padding_zp_offset,
        }
        total_txt_bytes += _write_tensor_txt(
            ldir / "q_bias.txt",
            name=f"model.{name}.bias",
            array=lp.q_bias.astype(np.int32),
            datatype="int32",
            quant_meta=b_meta,
        )

        rescale_files: dict[str, str] = {}
        rescale_txt_files: dict[str, str] = {}
        if lp.mode == "linear":
            assert lp.rescale_m0 is not None and lp.rescale_shift_n is not None
            m0_raw = lp.rescale_m0.astype(np.int32).tobytes(order="C")
            n_raw = lp.rescale_shift_n.astype(np.int32).tobytes(order="C")
            (ldir / "rescale_m0.bin").write_bytes(m0_raw)
            (ldir / "rescale_shift.bin").write_bytes(n_raw)
            total_binary_bytes += len(m0_raw) + len(n_raw)
            rescale_files = {
                "m0": f"{name}/rescale_m0.bin",
                "shift_n": f"{name}/rescale_shift.bin",
            }
            r_meta = {
                "mode": "linear",
                "formula": "M = (S_W * S_X) / S_out = 2^(-n) * (M0 / 2^31)",
                "granularity": lp.granularity,
                "identity_rescale": lp.identity_rescale,
                "output_scale (S_out)": lp.sy,
            }
            total_txt_bytes += _write_tensor_txt(
                ldir / "rescale_m0.txt",
                name=f"model.{name}.rescale_m0",
                array=lp.rescale_m0.astype(np.int32),
                datatype="int32",
                quant_meta=r_meta,
            )
            total_txt_bytes += _write_tensor_txt(
                ldir / "rescale_shift.txt",
                name=f"model.{name}.rescale_shift_n",
                array=lp.rescale_shift_n.astype(np.int32),
                datatype="int32",
                quant_meta=r_meta,
            )
            rescale_txt_files = {
                "m0_txt": f"{name}/rescale_m0.txt",
                "shift_n_txt": f"{name}/rescale_shift.txt",
            }
        else:
            assert lp.qformat_shift_k is not None
            k_raw = lp.qformat_shift_k.astype(np.int32).tobytes(order="C")
            (ldir / "shift_k.bin").write_bytes(k_raw)
            total_binary_bytes += len(k_raw)
            rescale_files = {"shift_k": f"{name}/shift_k.bin"}
            k_meta = {
                "mode": "qformat",
                "formula": "k = f_W + f_X - f_out (right shift by k bits)",
                "granularity": lp.granularity,
                "identity_rescale": lp.identity_rescale,
                "f_X": lp.fx,
                "f_out": lp.fy,
                "output_scale (S_out)": lp.sy,
            }
            total_txt_bytes += _write_tensor_txt(
                ldir / "shift_k.txt",
                name=f"model.{name}.shift_k",
                array=lp.qformat_shift_k.astype(np.int32),
                datatype="int32",
                quant_meta=k_meta,
            )
            rescale_txt_files = {"shift_k_txt": f"{name}/shift_k.txt"}

        in_act = calib.inputs.get(name) if calib is not None else None
        out_act = calib.outputs.get(name) if calib is not None else None
        target_lif = hw.lifs.get(lp.out_target_lif) if lp.out_target_lif else None
        total_txt_bytes += _write_activation_txt(
            ldir / "activation_params.txt", lp, in_act, out_act, target_lif
        )

        layer_manifest[name] = {
            "op_type": lp.op_type,
            "input_type": lp.input_type,
            "granularity": lp.granularity,
            "bits": lp.bits,
            "shape": list(lp.q_weight.shape),
            "q_weight_file": f"{name}/q_weight.bin",
            "q_weight_txt": f"{name}/q_weight.txt",
            "q_weight_bytes": w_bytes,
            "q_bias_file": f"{name}/q_bias.bin",
            "q_bias_txt": f"{name}/q_bias.txt",
            "q_bias_bytes": b_bytes,
            "activation_params_txt": f"{name}/activation_params.txt",
            "zx": lp.zx,
            "zy": lp.zy,
            "x_unsigned": lp.x_unsigned,
            "x_bits": lp.x_bits,
            "y_bits": lp.y_bits,
            "has_padding_zp_offset": lp.has_padding_zp_offset,
            "identity_rescale": lp.identity_rescale,
            "out_target_lif": lp.out_target_lif,
            "rescale_files": rescale_files,
            "rescale_txt_files": rescale_txt_files,
        }

    # Export quantized prompt vectors separately (binary + companion .txt)
    prompt_manifest: dict[str, Any] = {}
    for pname, p_res in hw.prompts.items():
        pdir = out_dir / pname
        pdir.mkdir(parents=True, exist_ok=True)
        p_bytes = _write_q_tensor(pdir / "q_tensor.bin", p_res.q_weight, p_res.bits)
        total_binary_bytes += p_bytes
        quant_weight_only_bytes += p_bytes
        orig_fp32_weight_bytes += int(p_res.q_weight.size) * 4

        p_meta: dict[str, Any] = {
            "mode": p_res.mode,
            "bits": p_res.bits,
            "granularity": p_res.granularity,
            "zero_point": 0,
            "scale": float(p_res.scale[0]),
        }
        if p_res.frac_bits is not None:
            p_meta["frac_bits (f)"] = int(p_res.frac_bits[0])
        total_txt_bytes += _write_tensor_txt(
            pdir / "q_tensor.txt",
            name=pname,
            array=p_res.q_weight.astype(np.int8),
            datatype="int8" if p_res.bits == 8 else "int4 (two's complement, packed 2/byte)",
            quant_meta=p_meta,
        )

        prompt_manifest[pname] = {
            "shape": list(p_res.shape),
            "bits": p_res.bits,
            "mode": p_res.mode,
            "zero_point": 0,
            "scale": float(p_res.scale[0]),
            "frac_bits": int(p_res.frac_bits[0]) if p_res.frac_bits is not None else None,
            "q_tensor_file": f"{pname}/q_tensor.bin",
            "q_tensor_txt": f"{pname}/q_tensor.txt",
            "bytes": p_bytes,
        }

    # Export LIF neuron integer parameters (JSON + .txt)
    lif_payload = {
        name: {
            "u_bits": lp.u_bits,
            "scale_u": lp.scale_u,
            "frac_bits_u": lp.frac_bits_u,
            "q_vth": lp.q_vth,
            "beta_mode": lp.beta_mode,
            "k_beta": lp.k_beta,
            "q_beta": lp.q_beta,
            "beta_fixed_bits": lp.beta_fixed_bits,
            "input_shift_k": lp.input_shift_k,
            "su_eq_sw_applied": lp.su_eq_sw_applied,
        }
        for name, lp in hw.lifs.items()
    }
    (out_dir / "lif_params.json").write_text(json.dumps(lif_payload, indent=2), encoding="utf-8")
    total_txt_bytes += _write_lif_txt(out_dir / "lif_params.txt", hw.lifs)

    compression_ratio = orig_fp32_weight_bytes / max(total_binary_bytes, 1)
    weights_only_ratio = orig_fp32_weight_bytes / max(quant_weight_only_bytes, 1)
    saved_bytes = orig_fp32_weight_bytes - total_binary_bytes
    saved_pct = 100.0 * saved_bytes / max(orig_fp32_weight_bytes, 1)
    weights_saved_bytes = orig_fp32_weight_bytes - quant_weight_only_bytes
    weights_saved_pct = 100.0 * weights_saved_bytes / max(orig_fp32_weight_bytes, 1)

    manifest: dict[str, Any] = {
        "format": "spiliformer_snn_ptq_v2",
        "mode": cfg.mode,
        "weight_bits": cfg.bits,
        "membrane_bits": cfg.u_bits,
        "beta_mode": cfg.beta_mode,
        "su_eq_sw": cfg.su_eq_sw,
        "num_layers": len(layer_manifest),
        "num_lifs": len(lif_payload),
        "num_prompts": len(prompt_manifest),
        "orig_fp32_weight_bytes": orig_fp32_weight_bytes,
        "exported_binary_bytes": total_binary_bytes,
        "weight_compression_ratio": round(compression_ratio, 3),
        "size_comparison": {
            "fp32_weights_and_prompts": size_breakdown(orig_fp32_weight_bytes),
            "ptq_weights_and_prompts_only": size_breakdown(quant_weight_only_bytes),
            "ptq_weights_only_saved": size_breakdown(weights_saved_bytes),
            "ptq_weights_only_saved_pct": round(weights_saved_pct, 2),
            "ptq_weights_only_ratio": round(weights_only_ratio, 3),
            "ptq_full_binary_package": size_breakdown(total_binary_bytes),
            "ptq_full_binary_saved": size_breakdown(saved_bytes),
            "ptq_full_binary_saved_pct": round(saved_pct, 2),
            "ptq_full_binary_ratio": round(compression_ratio, 3),
            "inspection_txt_files_separate": size_breakdown(total_txt_bytes),
        },
        "layers": layer_manifest,
        "prompts": prompt_manifest,
        "lif_params_file": "lif_params.json",
        "lif_params_txt": "lif_params.txt",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if metrics is not None and metrics.recommend_qat:
        qat_cfg = {
            "reason": (
                f"Model accuracy drop {metrics.drop_acc1:.3f}% exceeded threshold "
                f"{cfg.accuracy_drop_threshold:.3f}%"
            ),
            "init_export_dir": str(out_dir),
            "config": cfg.to_dict(),
        }
        (out_dir / "qat_init_config.json").write_text(json.dumps(qat_cfg, indent=2), encoding="utf-8")

    return out_dir, manifest


def write_summary_markdown(
    cfg: PTQConfig,
    metrics: ValidationMetrics | None,
    manifest: dict[str, Any],
    export_dir: Path,
    report_dir: Path,
) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    md_path = report_dir / "ptq_summary.md"
    sc = manifest["size_comparison"]
    fp = sc["fp32_weights_and_prompts"]
    wo = sc["ptq_weights_and_prompts_only"]
    w_sv = sc["ptq_weights_only_saved"]
    fb = sc["ptq_full_binary_package"]
    f_sv = sc["ptq_full_binary_saved"]
    tx = sc["inspection_txt_files_separate"]

    lines = [
        "# Báo cáo PTQ SNN/LIF-aware cho SpiLiFormer",
        "",
        f"- **Mode**: `{cfg.mode}` | **W bits**: `{cfg.bits}` | **U bits**: `{cfg.u_bits}` | **`S_U = S_W`**: `{cfg.su_eq_sw}`",
        f"- **Weight granularity**: `{cfg.weight_granularity}` | **W outlier**: `{cfg.outlier_method}` | **Act/U outlier**: `{cfg.act_outlier_method}`",
        f"- **Beta mode**: `{cfg.beta_mode}` | **Calibration**: `{cfg.calib_samples}` mẫu (`{cfg.calib_split}`)",
        f"- **Export dir**: `{export_dir}`",
        "",
        "## So sánh dung lượng nhị phân triển khai",
        "",
        "| Hạng mục | MB | KB | Bytes | Tỷ lệ nén | Giảm (%) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| FP32 gốc (weights + prompts) | {fp['mb']:.4f} | {fp['kb']:.2f} | {fp['bytes']:,} | 1.00× | 0.00% |",
        f"| PTQ chỉ weights + prompts | {wo['mb']:.4f} | {wo['kb']:.2f} | {wo['bytes']:,} | {sc['ptq_weights_only_ratio']:.2f}× | {sc['ptq_weights_only_saved_pct']:.2f}% |",
        f"| PTQ đầy đủ (W + bias + rescale + prompts) | {fb['mb']:.4f} | {fb['kb']:.2f} | {fb['bytes']:,} | **{sc['ptq_full_binary_ratio']:.2f}×** | **{sc['ptq_full_binary_saved_pct']:.2f}%** |",
        f"| Tiết kiệm (chỉ weights + prompts) | {w_sv['mb']:.4f} | {w_sv['kb']:.2f} | {w_sv['bytes']:,} | — | — |",
        f"| Tiết kiệm (gói nhị phân đầy đủ) | {f_sv['mb']:.4f} | {f_sv['kb']:.2f} | {f_sv['bytes']:,} | — | — |",
        "",
        f"> Các file `.txt` kiểm tra (tách riêng, không dùng khi nạp triển khai): **{tx['mb']:.4f} MB ({tx['kb']:.2f} KB, {tx['bytes']:,} B)**.",
        "",
    ]
    if metrics is not None:
        lines.extend(
            [
                "## Kết quả kiểm thử mô hình SpiLiFormer trên RAF-DB",
                "",
                "| Chỉ số | Giá trị |",
                "|---|---:|",
                f"| Số mẫu (`{cfg.val_split}`) | {metrics.samples:,} |",
                f"| FP32 Top-1 Acc (%) | {metrics.fp32_acc1:.2f} |",
                f"| PTQ Top-1 Acc (%) | {metrics.ptq_acc1:.2f} |",
                f"| Độ giảm ΔAcc (%) | {metrics.drop_acc1:+.2f} |",
                f"| Top-1 Agreement (%) | {metrics.agreement:.2f} |",
                f"| Logit Cosine Sim | {metrics.cosine_sim:.6f} |",
                f"| Logit MSE | {metrics.mse:.6e} |",
                f"| Max Abs Diff | {metrics.max_abs_diff:.6f} |",
                "",
                f"- **Khuyến nghị QAT**: `{'Có (ΔAcc > ' + str(cfg.accuracy_drop_threshold) + '%)' if metrics.recommend_qat else 'Không (đạt yêu cầu)'}`",
                "",
            ]
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path
