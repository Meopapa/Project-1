"""Configuration and layer taxonomy for SpiLiFormer SNN/LIF-aware PTQ."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

QuantMode = Literal["linear", "qformat"]
OutlierMethod = Literal["auto", "none", "percentile", "mse", "kl"]
BetaMode = Literal["pow2", "fixed"]

# Only these three layers receive continuous floating-point inputs.
# All other 30 Conv1d/Conv2d layers receive exact integer spike/residual-spike tensors
# ({0, 1, ..., K}) where S_in = 1.0 and Z_in = 0.
CONTINUOUS_INPUT_LAYERS: tuple[str, ...] = (
    "patch_embed1.proj_conv",
    "decoder.0.0.decoder_linear",
    "head",
)

# Layers whose output goes directly into a MultiStepLIFNode (possibly via MaxPool/Add)
# vs final logits (`head`).
LOGIT_OUTPUT_LAYERS: tuple[str, ...] = ("head",)

# Special non-layer vector parameters used in feedback() cosine similarity.
PROMPT_PARAM_NAMES: tuple[str, ...] = ("model.prompt", "model.prompt_2")


@dataclass
class PTQConfig:
    """Full configuration for the 5-step SNN/LIF-aware PTQ pipeline."""

    bits: int = 8
    u_bits: int = 16
    mode: QuantMode = "linear"
    su_eq_sw: bool = False
    granularity_ratio_threshold: float = 10.0
    weight_granularity: Literal["auto", "per_tensor", "per_channel"] = "auto"
    outlier_method: OutlierMethod = "auto"
    act_outlier_method: OutlierMethod = "auto"
    percentile: float = 99.9
    kurtosis_threshold: float = 6.0
    outlier_ratio_threshold: float = 1.25
    beta_mode: BetaMode = "pow2"
    beta_fixed_bits: int = 8
    lif_pow2_scale: bool = False
    lif_min_vth_bits: int = 4
    calib_samples: int = 256
    calib_split: str = "train"
    val_split: str = "test"
    val_samples: int = 0  # 0 means evaluate entire split
    batch_size: int = 16
    num_workers: int = 4
    accuracy_drop_threshold: float = 1.0
    device: str = "cuda"

    params_dir: Path = Path("params")
    checkpoint_path: Path = Path("model/checkpoint-best.pth")
    config_path: Path = Path("model/config.yaml")
    data_dir: Path = Path("/home/meopapa/main_data/PRJ1/server/Raf-df")
    output_dir: Path = Path("quantized_export")
    report_dir: Path = Path("reports")

    def validate(self) -> None:
        if self.bits not in (4, 8):
            raise ValueError(f"bits must be 4 or 8, got {self.bits}")
        if self.u_bits not in (12, 16):
            raise ValueError(f"u_bits must be 12 or 16, got {self.u_bits}")
        if self.mode not in ("linear", "qformat"):
            raise ValueError(f"mode must be 'linear' or 'qformat', got {self.mode}")
        if self.weight_granularity not in ("auto", "per_tensor", "per_channel"):
            raise ValueError(f"Unsupported weight_granularity: {self.weight_granularity}")
        if self.outlier_method not in ("auto", "none", "percentile", "mse", "kl"):
            raise ValueError(f"Unsupported outlier_method: {self.outlier_method}")
        if self.act_outlier_method not in ("auto", "none", "percentile", "mse", "kl"):
            raise ValueError(f"Unsupported act_outlier_method: {self.act_outlier_method}")
        if self.beta_mode not in ("pow2", "fixed"):
            raise ValueError(f"Unsupported beta_mode: {self.beta_mode}")
        if not (50.0 < self.percentile <= 100.0):
            raise ValueError(f"percentile must be in (50, 100], got {self.percentile}")
        if self.lif_min_vth_bits < 0 or self.lif_min_vth_bits >= self.u_bits:
            raise ValueError(
                f"lif_min_vth_bits must be in [0, {self.u_bits}), got {self.lif_min_vth_bits}"
            )

    def export_subdir(self) -> Path:
        tag = f"{self.mode}_w{self.bits}_u{self.u_bits}"
        if self.su_eq_sw:
            tag += "_sueqsw"
        return self.output_dir / tag

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        for key in ("params_dir", "checkpoint_path", "config_path", "data_dir", "output_dir", "report_dir"):
            data[key] = str(data[key])
        return data
