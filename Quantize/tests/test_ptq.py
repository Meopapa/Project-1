"""Unit tests for SpiLiFormer SNN/LIF-aware PTQ math, LIF sim, and binary export."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepLIFNode

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ptq.io import create_folded_fp32_model
from model.spiliformer import FB_LiDiff_Attention
from ptq.calibration import ActivationQuantParams, CalibrationResult, _calibrate_single_lif
from ptq.config import PTQConfig
from ptq.export import (
    export_quantized_package,
    pack_int4,
    unpack_int4,
    write_summary_markdown,
)
from ptq.hardware_params import (
    HardwareLIFParams,
    HardwareLayerParams,
    HardwareParameterSet,
    _compute_bias_and_zp,
)
from ptq.int_sim import QuantConvLinear, QuantLIFNode, ValidationMetrics
from ptq.quant_math import (
    decompose_multiplier,
    qformat_from_scale,
    reconstruct_multiplier,
)
from ptq.weight_quant import QuantizedWeightResult, _quantize_single_tensor_symmetric


class TestPTQMath(unittest.TestCase):
    def test_multiplier_decomposition_roundtrip(self) -> None:
        for m in [1e-6, 0.00314159, 0.125, 0.5, 0.999, 1.0, 2.71828, 37.5]:
            m0, n = decompose_multiplier(m)
            # M0 in [0.5, 1) * 2^31
            self.assertGreaterEqual(m0, 1 << 30)
            self.assertLess(m0, 1 << 31)
            m_hat = reconstruct_multiplier(m0, n)
            rel_err = abs(m_hat - m) / m
            self.assertLess(rel_err, 1e-7, f"Failed for m={m}: m_hat={m_hat}")

    def test_qformat_scale_is_power_of_two(self) -> None:
        for s in [0.001, 0.015, 0.03125, 0.2, 1.5]:
            qs, f = qformat_from_scale(s, floor_only=True)
            self.assertAlmostEqual(qs, 2.0 ** (-f), places=15)
            self.assertGreaterEqual(qs, s)
            self.assertLess(qs, s * 2.0 + 1e-15)

    def test_int4_pack_unpack_roundtrip(self) -> None:
        for n in [1, 2, 7, 16, 100, 101]:
            rng = np.random.default_rng(123)
            vals = rng.integers(-8, 8, size=(n,), dtype=np.int8)
            raw = pack_int4(vals)
            self.assertEqual(len(raw), (n + 1) // 2)
            unpacked = unpack_int4(raw, n)
            np.testing.assert_array_equal(vals, unpacked)

    def test_per_tensor_vs_per_channel_granularity(self) -> None:
        rng = np.random.default_rng(0)
        w_uniform = rng.normal(0.0, 0.1, size=(16, 8, 3, 3)).astype(np.float32)
        cfg = PTQConfig(bits=8, mode="linear", granularity_ratio_threshold=10.0)
        res_u = _quantize_single_tensor_symmetric("u", "Conv2d", w_uniform, cfg)
        self.assertEqual(res_u.granularity, "per_tensor")
        self.assertEqual(res_u.zero_point, 0)

        w_skew = w_uniform.copy()
        w_skew[0] *= 25.0  # >10x channel amplitude ratio
        res_s = _quantize_single_tensor_symmetric("s", "Conv2d", w_skew, cfg)
        self.assertEqual(res_s.granularity, "per_channel")
        self.assertEqual(res_s.scale.size, 16)
        self.assertGreater(res_s.channel_ratio, 10.0)

    def test_bias_zp_compensation_linear_and_padded_conv(self) -> None:
        rng = np.random.default_rng(7)
        q_w_lin = rng.integers(-10, 10, size=(5, 4), dtype=np.int32)
        b_fold = rng.normal(0.0, 0.5, size=(5,)).astype(np.float32)
        s_w = np.full(5, 0.02, dtype=np.float32)
        s_x, z_x = 0.05, 13
        q_bias, q_b_raw, has_pad = _compute_bias_and_zp(
            "head", b_fold, q_w_lin, s_w, s_x, z_x, "Linear", ()
        )
        self.assertFalse(has_pad)
        q_x = rng.integers(0, 40, size=(3, 4), dtype=np.int32)
        lhs = q_x @ q_w_lin.T + q_bias[None, :]
        rhs = (q_x - z_x) @ q_w_lin.T + q_b_raw[None, :]
        np.testing.assert_array_equal(lhs, rhs)

        # Padded Conv2d: verify QuantConvLinear exact integer offset at borders
        q_w_conv = rng.integers(-6, 7, size=(4, 3, 3, 3), dtype=np.int32)
        b_conv = rng.normal(0.0, 0.2, size=(4,)).astype(np.float32)
        s_w_c = np.array([0.03], dtype=np.float32)
        qb_c, _, has_pad_c = _compute_bias_and_zp(
            "patch_embed1.proj_conv", b_conv, q_w_conv, s_w_c, s_x, z_x, "Conv2d", (1, 1)
        )
        self.assertTrue(has_pad_c)
        orig = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=True)
        hp = HardwareLayerParams(
            name="patch_embed1.proj_conv",
            op_type="Conv2d",
            input_type="continuous",
            granularity="per_tensor",
            bits=8,
            mode="linear",
            q_weight=q_w_conv,
            s_w=s_w_c,
            f_w=None,
            q_bias=qb_c,
            q_bias_raw=qb_c,
            zx=z_x,
            sx=s_x,
            fx=None,
            x_unsigned=True,
            x_bits=8,
            zy=0,
            sy=1.0,
            fy=None,
            y_bits=16,
            out_target_lif="patch_embed1.proj_lif",
            has_padding_zp_offset=True,
            rescale_m=np.array([1.0]),
            rescale_m0=np.array([1 << 30], dtype=np.int32),
            rescale_shift_n=np.array([-1], dtype=np.int32),
            qformat_shift_k=None,
            identity_rescale=True,
        )
        sim_conv = QuantConvLinear(orig, hp)
        q_in = rng.integers(0, 30, size=(2, 3, 6, 6)).astype(np.float64)
        x_float = ((q_in - z_x) * s_x).astype(np.float32)
        with torch.no_grad():
            got = sim_conv(torch.from_numpy(x_float)).numpy()
        ref_int = F.conv2d(
            torch.from_numpy(q_in - z_x),
            torch.from_numpy(q_w_conv.astype(np.float64)),
            torch.from_numpy(qb_c.astype(np.float64)),
            padding=1,
        ).numpy()
        np.testing.assert_allclose(got, ref_int, atol=1e-4)

    def test_quant_lif_matches_spikingjelly(self) -> None:
        torch.manual_seed(42)
        lif_fp = MultiStepLIFNode(tau=2.0, v_threshold=1.0, v_reset=0.0, detach_reset=True, backend="torch")
        lp = HardwareLIFParams(
            name="test_lif",
            u_bits=16,
            scale_u=1.0 / 64.0,
            frac_bits_u=6,
            q_vth=64,
            beta_mode="pow2",
            beta=0.5,
            k_beta=1,
            q_beta=None,
            beta_fixed_bits=None,
            input_shift_k=1,
            su_eq_sw_applied=False,
        )
        lif_q = QuantLIFNode(lp)

        # Input values that are exact multiples of scale_u
        x_int = torch.randint(-128, 192, (4, 2, 16), dtype=torch.int32)
        x_f = x_int.float() * lp.scale_u

        functional.reset_net(lif_fp)
        s_fp = lif_fp(x_f)
        lif_q.reset()
        s_q = lif_q(x_f)
        agreement = (s_fp == s_q).float().mean().item()
        self.assertGreater(agreement, 0.99, f"LIF spike agreement too low: {agreement}")

    def test_export_package_contains_no_fp32_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PTQConfig(bits=4, mode="linear", output_dir=Path(tmp))
            w_res = _quantize_single_tensor_symmetric(
                "model.prompt", "PromptVector", np.linspace(-1, 1, 16, dtype=np.float32), cfg, force_per_tensor=True
            )
            lp = HardwareLayerParams(
                name="head",
                op_type="Linear",
                input_type="continuous",
                granularity="per_tensor",
                bits=4,
                mode="linear",
                q_weight=np.arange(-8, 8, dtype=np.int32).reshape(2, 8),
                s_w=np.array([0.05], dtype=np.float32),
                f_w=None,
                q_bias=np.array([10, -5], dtype=np.int32),
                q_bias_raw=np.array([10, -5], dtype=np.int32),
                zx=0,
                sx=0.1,
                fx=None,
                x_unsigned=True,
                x_bits=4,
                zy=0,
                sy=0.1,
                fy=None,
                y_bits=8,
                out_target_lif=None,
                has_padding_zp_offset=False,
                rescale_m=np.array([0.25]),
                rescale_m0=np.array([1 << 30], dtype=np.int32),
                rescale_shift_n=np.array([1], dtype=np.int32),
                qformat_shift_k=None,
                identity_rescale=False,
            )
            hw = HardwareParameterSet(
                layers={"head": lp},
                lifs={},
                prompts={"model.prompt": w_res},
            )
            out_dir, manifest = export_quantized_package(hw, cfg)
            self.assertTrue((out_dir / "manifest.json").is_file())
            self.assertTrue((out_dir / "head" / "q_weight.bin").is_file())
            self.assertTrue((out_dir / "head" / "q_weight.txt").is_file())
            self.assertTrue((out_dir / "head" / "q_bias.txt").is_file())
            self.assertTrue((out_dir / "head" / "rescale_m0.txt").is_file())
            self.assertTrue((out_dir / "head" / "rescale_shift.txt").is_file())
            self.assertTrue((out_dir / "head" / "activation_params.txt").is_file())
            self.assertTrue((out_dir / "model.prompt" / "q_tensor.txt").is_file())
            self.assertTrue((out_dir / "lif_params.txt").is_file())
            # 16 INT4 values => 8 bytes
            self.assertEqual((out_dir / "head" / "q_weight.bin").stat().st_size, 8)
            self.assertEqual((out_dir / "model.prompt" / "q_tensor.bin").stat().st_size, 8)
            parsed = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["weight_bits"], 4)
            self.assertIn("mb", parsed["size_comparison"]["fp32_weights_and_prompts"])
            self.assertIn("kb", parsed["size_comparison"]["ptq_full_binary_package"])
            w_txt = (out_dir / "head" / "q_weight.txt").read_text(encoding="utf-8")
            self.assertIn("Quantization Parameters:", w_txt)
            self.assertIn("Values:", w_txt)
            act_txt = (out_dir / "head" / "activation_params.txt").read_text(encoding="utf-8")
            self.assertIn("scale (S_X): 0.1", act_txt)
            self.assertIn("target: continuous output", act_txt)
            # Round-trip INT4 weight check
            raw_w = (out_dir / "head" / "q_weight.bin").read_bytes()
            np.testing.assert_array_equal(unpack_int4(raw_w, 16).reshape(2, 8), lp.q_weight)

    def test_export_qformat_txt_and_summary_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = PTQConfig(
                bits=8,
                u_bits=16,
                mode="qformat",
                output_dir=tmp_path / "export",
                report_dir=tmp_path / "reports",
            )
            w_prompt = _quantize_single_tensor_symmetric(
                "model.prompt", "PromptVector", np.linspace(-0.5, 0.5, 8, dtype=np.float32), cfg, force_per_tensor=True
            )
            lp_conv = HardwareLayerParams(
                name="patch_embed1.proj_conv",
                op_type="Conv2d",
                input_type="continuous",
                granularity="per_channel",
                bits=8,
                mode="qformat",
                q_weight=np.arange(-12, 12, dtype=np.int32).reshape(2, 1, 3, 4),
                s_w=np.array([0.0625, 0.03125], dtype=np.float32),
                f_w=np.array([4, 5], dtype=np.int32),
                q_bias=np.array([4, -8], dtype=np.int32),
                q_bias_raw=np.array([4, -8], dtype=np.int32),
                zx=-1,
                sx=0.0625,
                fx=4,
                x_unsigned=False,
                x_bits=8,
                zy=0,
                sy=0.015625,
                fy=6,
                y_bits=16,
                out_target_lif="patch_embed1.proj_lif",
                has_padding_zp_offset=True,
                rescale_m=np.array([0.25, 0.125]),
                rescale_m0=None,
                rescale_shift_n=None,
                qformat_shift_k=np.array([2, 3], dtype=np.int32),
                identity_rescale=False,
            )
            lif_p = HardwareLIFParams(
                name="patch_embed1.proj_lif",
                u_bits=16,
                scale_u=0.015625,
                frac_bits_u=6,
                q_vth=64,
                beta_mode="pow2",
                beta=0.5,
                k_beta=1,
                q_beta=None,
                beta_fixed_bits=None,
                input_shift_k=1,
                su_eq_sw_applied=False,
            )
            calib = CalibrationResult(
                inputs={
                    "patch_embed1.proj_conv": ActivationQuantParams(
                        name="patch_embed1.proj_conv",
                        role="input",
                        symmetric=False,
                        unsigned=False,
                        bits=8,
                        scale=0.0625,
                        zero_point=-1,
                        frac_bits=4,
                        r_min=-8.0,
                        r_max=7.9375,
                        obs_min=-2.1,
                        obs_max=2.4,
                        diagnostics={},
                    )
                },
                outputs={},
                lifs={},
            )
            hw = HardwareParameterSet(
                layers={"patch_embed1.proj_conv": lp_conv},
                lifs={"patch_embed1.proj_lif": lif_p},
                prompts={"model.prompt": w_prompt},
            )
            metrics = ValidationMetrics(
                samples=100,
                fp32_acc1=85.0,
                ptq_acc1=84.5,
                drop_acc1=0.5,
                agreement=95.0,
                cosine_sim=0.99,
                mse=0.01,
                max_abs_diff=0.5,
                recommend_qat=False,
            )
            out_dir, manifest = export_quantized_package(hw, cfg, calib=calib, metrics=metrics)
            self.assertTrue((out_dir / "patch_embed1.proj_conv" / "shift_k.txt").is_file())
            w_txt = (out_dir / "patch_embed1.proj_conv" / "q_weight.txt").read_text(encoding="utf-8")
            self.assertIn("frac_bits (f_W): [4, 5]", w_txt)
            k_txt = (out_dir / "patch_embed1.proj_conv" / "shift_k.txt").read_text(encoding="utf-8")
            self.assertIn("k = f_W + f_X - f_out", k_txt)
            act_txt = (out_dir / "patch_embed1.proj_conv" / "activation_params.txt").read_text(encoding="utf-8")
            self.assertIn("obs_min: -2.1", act_txt)
            self.assertIn("target: LIF membrane (patch_embed1.proj_lif)", act_txt)
            lif_txt = (out_dir / "lif_params.txt").read_text(encoding="utf-8")
            self.assertIn("[patch_embed1.proj_lif]", lif_txt)
            self.assertIn("q_vth: 64", lif_txt)

            md_path = write_summary_markdown(cfg, metrics, manifest, out_dir, cfg.report_dir)
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("| Hạng mục | MB | KB | Bytes | Tỷ lệ nén | Giảm (%) |", md_text)
            self.assertIn("FP32 Top-1 Acc (%)", md_text)
            self.assertNotIn("Pass 1", md_text)
            self.assertNotIn("Pass 2", md_text)

    def test_fb_attention_v_conv_folding_no_double_bias(self) -> None:
        torch.manual_seed(0)
        attn = FB_LiDiff_Attention(dim=16, num_heads=2).eval()
        with torch.no_grad():
            for bn_name in ("q_bn", "k_bn", "v_bn", "proj_bn"):
                bn = getattr(attn, bn_name)
                bn.weight.copy_(torch.linspace(0.7, 1.3, 16))
                bn.bias.copy_(torch.linspace(-0.4, 0.5, 16))
                bn.running_mean.copy_(torch.linspace(-0.3, 0.3, 16))
                bn.running_var.copy_(torch.linspace(0.5, 1.5, 16))

        x = (torch.rand(4, 2, 16, 4, 4) > 0.5).float()
        feedback = (torch.rand(4, 2, 16, 16) > 0.5).float()

        functional.reset_net(attn)
        with torch.no_grad():
            y_raw = attn(x, feedback=feedback)

        folded = create_folded_fp32_model(attn, folded_params=None).eval()
        self.assertIsInstance(folded.v_bn, nn.Identity)
        functional.reset_net(folded)
        with torch.no_grad():
            y_folded = folded(x, feedback=feedback)

        self.assertTrue(
            torch.allclose(y_raw, y_folded, atol=1e-4, rtol=1e-4),
            f"Max diff raw vs folded: {(y_raw - y_folded).abs().max().item()}",
        )

        # Verify QuantConvLinear in Pass 2 applies q_bias exactly once (no double bias).
        scale_v = 1.0 / 64.0
        q_w = torch.randint(-20, 21, (16, 16, 1), dtype=torch.int32)
        q_b = torch.randint(-15, 16, (16,), dtype=torch.int32)
        with torch.no_grad():
            folded.v_conv.weight.copy_(q_w.float() * scale_v)
            folded.v_conv.bias.copy_(q_b.float() * scale_v)

        hp_v = HardwareLayerParams(
            name="v_conv",
            op_type="Conv1d",
            input_type="spike",
            granularity="per_tensor",
            bits=8,
            mode="linear",
            q_weight=q_w.numpy(),
            s_w=np.array([scale_v], dtype=np.float32),
            f_w=None,
            q_bias=q_b.numpy(),
            q_bias_raw=q_b.numpy(),
            zx=0,
            sx=1.0,
            fx=None,
            x_unsigned=True,
            x_bits=4,
            zy=0,
            sy=scale_v,
            fy=None,
            y_bits=16,
            out_target_lif="v_lif",
            has_padding_zp_offset=False,
            rescale_m=np.array([1.0]),
            rescale_m0=np.array([1 << 30], dtype=np.int32),
            rescale_shift_n=np.array([-1], dtype=np.int32),
            qformat_shift_k=None,
            identity_rescale=True,
        )
        folded_q = create_folded_fp32_model(folded, folded_params=None).eval()
        folded_q.v_conv = QuantConvLinear(folded.v_conv, hp_v)

        functional.reset_net(folded)
        functional.reset_net(folded_q)
        with torch.no_grad():
            y_fp = folded(x, feedback=feedback)
            y_q = folded_q(x, feedback=feedback)
        self.assertTrue(
            torch.allclose(y_fp, y_q, atol=1e-4, rtol=1e-4),
            f"Max diff folded FP32 vs QuantConvLinear v_conv: {(y_fp - y_q).abs().max().item()}",
        )

    def test_lif_pow2_scale_and_attn_lif_resolution(self) -> None:
        # 1. Dynamic pow2 scale for attn_lif nodes in linear mode with lif_pow2_scale=True
        cfg_pow2 = PTQConfig(mode="linear", u_bits=16, lif_pow2_scale=True, act_outlier_method="mse")
        edges = np.linspace(-10.0, 10.0, 101)
        hist = np.ones(100, dtype=np.float64)

        tssa_attn = _calibrate_single_lif(
            lif_name="stage2.0.tssa.attn_lif",
            hist=hist,
            edges=edges,
            r_min_obs=-12.0,
            r_max_obs=12.0,
            v_th=0.5,
            tau=2.0,
            q_weights={},
            cfg=cfg_pow2,
        )
        self.assertIsNotNone(tssa_attn.frac_bits_u)
        self.assertAlmostEqual(tssa_attn.scale_u, 2.0 ** (-tssa_attn.frac_bits_u), places=15)
        self.assertGreaterEqual(int(round(tssa_attn.v_threshold / tssa_attn.scale_u)), 128)
        self.assertFalse(tssa_attn.diagnostics["would_clamp_peak"])

        fb_attn = _calibrate_single_lif(
            lif_name="stage3.0.attn.attn_lif",
            hist=hist,
            edges=edges,
            r_min_obs=-40.375,
            r_max_obs=40.375,
            v_th=0.5,
            tau=2.0,
            q_weights={},
            cfg=cfg_pow2,
        )
        self.assertIsNotNone(fb_attn.frac_bits_u)
        self.assertAlmostEqual(fb_attn.scale_u, 2.0 ** (-fb_attn.frac_bits_u), places=15)
        self.assertGreaterEqual(int(round(fb_attn.v_threshold / fb_attn.scale_u)), 128)
        self.assertFalse(fb_attn.diagnostics["would_clamp_peak"])

        # 2. Regular LIF in linear mode with lif_pow2_scale=True snaps to 2^(-f_U) and flags clipping
        skew_edges = np.linspace(-10.0, 10.0, 201)
        skew_hist = np.zeros(200, dtype=np.float64)
        skew_hist[90:110] = 1000.0
        skew_hist[-1] = 10.0  # 0.05% tail outlier at ~9.95
        cfg_pct = PTQConfig(
            mode="linear",
            u_bits=16,
            lif_pow2_scale=True,
            act_outlier_method="percentile",
            percentile=99.0,
        )
        reg_lif = _calibrate_single_lif(
            lif_name="stage1.0.mlp.fc1_lif",
            hist=skew_hist,
            edges=skew_edges,
            r_min_obs=-1.0,
            r_max_obs=10.0,
            v_th=1.0,
            tau=2.0,
            q_weights={},
            cfg=cfg_pct,
        )
        self.assertIsNotNone(reg_lif.frac_bits_u)
        self.assertAlmostEqual(reg_lif.scale_u, 2.0 ** (-reg_lif.frac_bits_u), places=15)
        self.assertIn("headroom_pct", reg_lif.diagnostics)
        self.assertIn("would_clamp_peak", reg_lif.diagnostics)
        self.assertTrue(reg_lif.diagnostics["would_clamp_peak"])

        # 3. su_eq_sw guard: blocks coarse S_W (v_th/S_W < 16) and non-pow2 S_W when lif_pow2_scale=True
        def _fake_qw(scale_val: float, frac: int | None) -> dict[str, QuantizedWeightResult]:
            return {
                "stage1.0.mlp.fc1_conv": QuantizedWeightResult(
                    name="stage1.0.mlp.fc1_conv",
                    op_type="Conv2d",
                    shape=(8, 8, 1, 1),
                    granularity="per_tensor",
                    bits=8,
                    mode="linear",
                    q_weight=np.zeros((8, 8, 1, 1), dtype=np.int32),
                    scale=np.array([scale_val], dtype=np.float32),
                    frac_bits=np.array([frac], dtype=np.int32) if frac is not None else None,
                    zero_point=0,
                    channel_ratio=1.0,
                    alpha=np.array([1.0], dtype=np.float32),
                    mse=0.0,
                    sqnr_db=40.0,
                    diagnostics={},
                )
            }

        cfg_sueq = PTQConfig(mode="linear", u_bits=16, su_eq_sw=True, lif_min_vth_bits=4)
        blocked_coarse = _calibrate_single_lif(
            lif_name="stage1.0.mlp.fc1_lif",
            hist=hist,
            edges=edges,
            r_min_obs=-5.0,
            r_max_obs=5.0,
            v_th=1.0,
            tau=2.0,
            q_weights=_fake_qw(0.1, None),  # q_vth would be 10 < 16
            cfg=cfg_sueq,
        )
        self.assertFalse(blocked_coarse.su_eq_sw_applied)

        allowed_fine = _calibrate_single_lif(
            lif_name="stage1.0.mlp.fc1_lif",
            hist=hist,
            edges=edges,
            r_min_obs=-5.0,
            r_max_obs=5.0,
            v_th=1.0,
            tau=2.0,
            q_weights=_fake_qw(0.02, None),  # q_vth = 50 >= 16
            cfg=cfg_sueq,
        )
        self.assertTrue(allowed_fine.su_eq_sw_applied)

        cfg_conflict = PTQConfig(mode="linear", u_bits=16, su_eq_sw=True, lif_pow2_scale=True)
        blocked_non_pow2 = _calibrate_single_lif(
            lif_name="stage1.0.mlp.fc1_lif",
            hist=hist,
            edges=edges,
            r_min_obs=-5.0,
            r_max_obs=5.0,
            v_th=1.0,
            tau=2.0,
            q_weights=_fake_qw(0.02, None),
            cfg=cfg_conflict,
        )
        self.assertFalse(blocked_non_pow2.su_eq_sw_applied)


if __name__ == "__main__":
    unittest.main()
