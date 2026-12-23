#!/usr/bin/env python3
"""CLI entrypoint for SpiLiFormer SNN/LIF-aware 5-step PTQ pipeline.

Example:
  /home/meopapa/.venvs/spiliformer_rafdb/bin/python run_ptq.py \
      --bits 8 --u-bits 16 --mode linear --outlier auto \
      --data-dir /home/meopapa/main_data/PRJ1/server/Raf-df
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ptq.calibration import run_calibration, save_calibration_report  # noqa: E402
from ptq.config import PTQConfig  # noqa: E402
from ptq.export import export_quantized_package, format_size, write_summary_markdown  # noqa: E402
from ptq.hardware_params import build_hardware_params, save_hardware_report  # noqa: E402
from ptq.int_sim import (  # noqa: E402
    build_quant_sim_model,
    evaluate_fp32_vs_ptq,
    save_validation_report,
)
from ptq.io import (  # noqa: E402
    build_rafdb_loader,
    build_raw_fp32_model,
    create_folded_fp32_model,
    load_folded_params,
)
from ptq.weight_quant import quantize_all_weights, save_weight_report  # noqa: E402


def parse_args() -> tuple[PTQConfig, bool]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--u-bits", type=int, choices=(12, 16), default=16)
    parser.add_argument("--mode", choices=("linear", "qformat"), default="linear")
    parser.add_argument("--su-eq-sw", action="store_true", help="Set S_U = S_W when q_U fits without overflow")
    parser.add_argument("--weight-granularity", choices=("auto", "per_tensor", "per_channel"), default="auto")
    parser.add_argument("--granularity-ratio", type=float, default=10.0)
    parser.add_argument("--outlier", choices=("auto", "none", "percentile", "mse", "kl"), default="auto")
    parser.add_argument("--act-outlier", choices=("auto", "none", "percentile", "mse", "kl"), default="auto")
    parser.add_argument("--percentile", type=float, default=99.9)
    parser.add_argument("--beta-mode", choices=("pow2", "fixed"), default="pow2")
    parser.add_argument("--beta-fixed-bits", type=int, default=8)
    parser.add_argument(
        "--lif-pow2-scale",
        action="store_true",
        help="Snap LIF scale_u to 2^(-f_U) even in linear mode",
    )
    parser.add_argument("--calib-samples", type=int, default=256)
    parser.add_argument("--calib-split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--val-split", choices=("val", "test"), default="test")
    parser.add_argument("--val-samples", type=int, default=0, help="0 = full split")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--params-dir", type=Path, default=Path("params"))
    parser.add_argument("--checkpoint", type=Path, default=Path("model/checkpoint-best.pth"))
    parser.add_argument("--config", type=Path, default=Path("model/config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("/home/meopapa/main_data/PRJ1/server/Raf-df"))
    parser.add_argument("--output-dir", type=Path, default=Path("quantized_export"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    cfg = PTQConfig(
        bits=args.bits,
        u_bits=args.u_bits,
        mode=args.mode,
        su_eq_sw=args.su_eq_sw,
        granularity_ratio_threshold=args.granularity_ratio,
        weight_granularity=args.weight_granularity,
        outlier_method=args.outlier,
        act_outlier_method=args.act_outlier,
        percentile=args.percentile,
        beta_mode=args.beta_mode,
        beta_fixed_bits=args.beta_fixed_bits,
        lif_pow2_scale=args.lif_pow2_scale,
        calib_samples=args.calib_samples,
        calib_split=args.calib_split,
        val_split=args.val_split,
        val_samples=args.val_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        params_dir=args.params_dir,
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        report_dir=args.report_dir,
    )
    cfg.validate()
    return cfg, args.skip_eval


def main() -> None:
    t0 = time.perf_counter()
    cfg, skip_eval = parse_args()
    print(
        f"=== SpiLiFormer SNN/LIF-aware PTQ: mode={cfg.mode}, W=INT{cfg.bits}, U=INT{cfg.u_bits}, "
        f"gran={cfg.weight_granularity}, w_out={cfg.outlier_method}, a_out={cfg.act_outlier_method}, "
        f"su_eq_sw={cfg.su_eq_sw} ===",
        flush=True,
    )

    # Step 1: Load model & verify BN-folded params/
    raw_model = build_raw_fp32_model(cfg.checkpoint_path, cfg.config_path, device="cpu")
    folded = load_folded_params(cfg.params_dir, raw_model=raw_model)
    folded_model = create_folded_fp32_model(raw_model, folded_params=folded)
    print(
        f"[Step 1] Loaded & verified {len(folded.layers)} BN-folded layers "
        f"+ {len(folded.prompts)} prompt vectors.",
        flush=True,
    )

    # Step 2: Quantize W_fold & prompts
    q_weights, q_prompts = quantize_all_weights(folded, cfg)
    w_json, w_csv = save_weight_report(q_weights, q_prompts, cfg.report_dir)
    n_pc = sum(1 for w in q_weights.values() if w.granularity == "per_channel")
    avg_sqnr = sum(w.sqnr_db for w in q_weights.values()) / max(len(q_weights), 1)
    print(
        f"[Step 2] Quantized weights ({n_pc} per-channel, {len(q_weights)-n_pc} per-tensor), "
        f"mean SQNR={avg_sqnr:.2f} dB -> {w_json}",
        flush=True,
    )

    # Step 3: Calibration (U_pre[t] for LIFs + continuous X/Y)
    calib_loader, n_calib = build_rafdb_loader(
        cfg.data_dir,
        split=cfg.calib_split,
        input_size=224,
        batch_size=cfg.batch_size,
        max_samples=cfg.calib_samples,
        num_workers=cfg.num_workers,
    )
    calib = run_calibration(folded_model, calib_loader, q_weights, cfg)
    c_json = save_calibration_report(calib, cfg.report_dir)
    n_sueq = sum(1 for l in calib.lifs.values() if l.su_eq_sw_applied)
    n_clamp = sum(1 for l in calib.lifs.values() if l.diagnostics.get("would_clamp_peak"))
    print(
        f"[Step 3] Calibrated {len(calib.lifs)} LIFs ({n_sueq} with S_U=S_W, {n_clamp} peak-clamped) "
        f"and {len(calib.inputs)} continuous inputs on {n_calib} images -> {c_json}",
        flush=True,
    )

    # Step 4: Fuse Bias, Rescale, and LIF parameters
    hw = build_hardware_params(folded, q_weights, q_prompts, calib, cfg)
    h_json = save_hardware_report(hw, cfg.report_dir)
    print(
        f"[Step 4] Built fused hardware params for {len(hw.layers)} layers & {len(hw.lifs)} LIFs -> {h_json}",
        flush=True,
    )

    # Step 5: Integer simulation validation & export
    metrics = None
    if not skip_eval:
        val_loader, n_val = build_rafdb_loader(
            cfg.data_dir,
            split=cfg.val_split,
            input_size=224,
            batch_size=cfg.batch_size,
            max_samples=cfg.val_samples,
            num_workers=cfg.num_workers,
        )
        sim_model = build_quant_sim_model(folded_model, hw)
        metrics = evaluate_fp32_vs_ptq(folded_model, sim_model, val_loader, cfg)
        v_json = save_validation_report(metrics, cfg.report_dir)
        print(
            f"[Step 5a] Evaluated {n_val} '{cfg.val_split}' images:\n"
            f"  FP32={metrics.fp32_acc1:.2f}% | PTQ={metrics.ptq_acc1:.2f}% | "
            f"drop={metrics.drop_acc1:+.2f}% | agree={metrics.agreement:.2f}% | "
            f"cos={metrics.cosine_sim:.5f} | mse={metrics.mse:.3e}\n"
            f"  Report: {v_json}",
            flush=True,
        )

    export_dir, manifest = export_quantized_package(hw, cfg, calib=calib, metrics=metrics)
    summary_md = write_summary_markdown(cfg, metrics, manifest, export_dir, cfg.report_dir)
    sc = manifest["size_comparison"]
    elapsed = time.perf_counter() - t0
    print(
        f"[Step 5b] Exported integer-only package -> {export_dir}\n"
        f"  FP32 orig:   {format_size(manifest['orig_fp32_weight_bytes'])}\n"
        f"  PTQ binary:  {format_size(manifest['exported_binary_bytes'])} "
        f"({sc['ptq_full_binary_ratio']:.2f}x, -{sc['ptq_full_binary_saved_pct']:.2f}%)\n"
        f"  PTQ saved:   {format_size(sc['ptq_full_binary_saved']['bytes'])}\n"
        f"  TXT inspect: {format_size(sc['inspection_txt_files_separate']['bytes'])}\n"
        f"Summary: {summary_md} (done in {elapsed:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
