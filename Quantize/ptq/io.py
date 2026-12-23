"""I/O helpers: load BN-folded parameters from params/, build folded FP32 model, and load Raf-df."""

from __future__ import annotations

import ast
import copy
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure shared `util.factory` is discoverable for model.spiliformer.
for _dep_root in (
    PROJECT_ROOT.parent / "server/raf_df_experiments/imagetnet_1k",
    PROJECT_ROOT.parent / "SpilLit/SpiLiFormer/imagetnet_1k",
):
    if (_dep_root / "util/factory.py").is_file() and str(_dep_root) not in sys.path:
        sys.path.insert(0, str(_dep_root))
        break

from model.spiliformer import build_model  # noqa: E402
from spikingjelly.clock_driven import functional  # noqa: E402
from spikingjelly.clock_driven.neuron import MultiStepLIFNode  # noqa: E402

from .config import CONTINUOUS_INPUT_LAYERS, PROMPT_PARAM_NAMES  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class FoldedLayerParams:
    """Folded weight/bias and structural metadata for a single Conv/Linear layer."""

    name: str
    op_type: str  # "Conv2d" | "Conv1d" | "Linear"
    weight: np.ndarray  # float32
    bias: np.ndarray  # float32
    input_type: str  # "continuous" | "spike"
    kernel_size: tuple[int, ...] = ()
    stride: tuple[int, ...] = ()
    padding: tuple[int, ...] = ()
    dilation: tuple[int, ...] = ()
    groups: int = 1
    fused_bn_name: str = ""


@dataclass
class FoldedParameterSet:
    """All BN-folded Conv/Linear layers plus prompt vectors."""

    layers: dict[str, FoldedLayerParams]
    prompts: dict[str, np.ndarray]


def _parse_info_txt(info_path: Path) -> tuple[str, tuple[int, ...], str, str]:
    text = info_path.read_text(encoding="utf-8")
    name_m = re.search(r"^Name:\s*(.+)$", text, re.MULTILINE)
    shape_m = re.search(r"^Shape:\s*(\(.+?\))$", text, re.MULTILINE)
    dtype_m = re.search(r"^Datatype:\s*(\S+)$", text, re.MULTILINE)
    bn_m = re.search(r"^Fused BatchNorm:\s*(.+)$", text, re.MULTILINE)
    if not (name_m and shape_m and dtype_m):
        raise ValueError(f"Malformed info.txt in {info_path}")
    name = name_m.group(1).strip()
    shape = tuple(ast.literal_eval(shape_m.group(1).strip()))
    dtype_str = dtype_m.group(1).strip()
    fused_bn = bn_m.group(1).strip() if bn_m else ""
    return name, shape, dtype_str, fused_bn


def _numpy_dtype(dtype_str: str) -> np.dtype:
    clean = dtype_str.removeprefix("torch.")
    return np.dtype(clean)


def read_param_tensor(folder: Path) -> tuple[str, np.ndarray, str]:
    """Read a tensor.bin + info.txt folder into (name, float32_ndarray, fused_bn)."""
    name, shape, dtype_str, fused_bn = _parse_info_txt(folder / "info.txt")
    raw = (folder / "tensor.bin").read_bytes()
    arr = np.frombuffer(raw, dtype=_numpy_dtype(dtype_str)).reshape(shape).astype(np.float32, copy=True)
    return name, arr, fused_bn


def load_model_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_raw_fp32_model(
    checkpoint_path: Path,
    config_path: Path,
    device: str = "cpu",
) -> nn.Module:
    """Build SpiLiFormer_Custom with torch backend and load checkpoint weights."""
    cfg = load_model_config(config_path)
    model = build_model(
        cfg.get("model", "SpiLiFormer_Custom"),
        T=int(cfg.get("time_step", 4)),
        num_classes=int(cfg.get("nb_classes", 7)),
        input_size=int(cfg.get("input_size", 224)),
        backend="torch",
        embed_dim=int(cfg.get("embed_dim", 192)),
        depth=int(cfg.get("depth", 4)),
        num_heads=int(cfg.get("num_heads", 4)),
        mlp_ratio=float(cfg.get("mlp_ratio", 2.5)),
    )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model", "model_state_dict", "net"):
            if isinstance(ckpt.get(key), dict):
                state = ckpt[key]
                break
    clean_state = {k.removeprefix("module."): v for k, v in state.items() if isinstance(v, torch.Tensor)}
    missing, unexpected = model.load_state_dict(clean_state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.eval()
    model.to(device)
    return model


def _fold_bn_into_layer(
    layer: nn.Module,
    bn: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mathematically fold BatchNorm1d/2d into Conv1d/2d or Linear weight & bias."""
    w = layer.weight.detach().float()
    if layer.bias is not None:
        b = layer.bias.detach().float()
    else:
        b = torch.zeros(w.shape[0], dtype=torch.float32, device=w.device)

    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    scale = gamma / torch.sqrt(var + bn.eps)

    bcast = [1] * w.ndim
    bcast[0] = -1
    w_fold = w * scale.view(*bcast)
    b_fold = (b - mean) * scale + beta
    return w_fold, b_fold


def _find_bn_pairs(model: nn.Module) -> list[tuple[str, str]]:
    """Return (conv_or_linear_attr_path, bn_attr_path) pairs inside each submodule."""
    pairs: list[tuple[str, str]] = []
    for mod_name, mod in model.named_modules():
        children = dict(mod.named_children())
        for child_name, child in children.items():
            if not isinstance(child, (nn.Conv2d, nn.Conv1d, nn.Linear)):
                continue
            # Match naming conventions in spiliformer.py and util/factory.py:
            # proj_conv -> proj_bn, proj1_conv -> proj1_bn, fc1_conv -> fc1_bn,
            # q_conv -> q_bn, decoder_linear -> decoder_bn
            stem = child_name
            for suffix in ("_conv", "_linear"):
                if stem.endswith(suffix):
                    stem = stem[: -len(suffix)]
                    break
            bn_name = f"{stem}_bn"
            if bn_name in children and isinstance(children[bn_name], (nn.BatchNorm1d, nn.BatchNorm2d)):
                prefix = f"{mod_name}." if mod_name else ""
                pairs.append((f"{prefix}{child_name}", f"{prefix}{bn_name}"))
    return pairs


def _set_submodule_attr(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _get_submodule(root: nn.Module, dotted_name: str) -> nn.Module:
    cur = root
    for part in dotted_name.split("."):
        cur = getattr(cur, part)
    return cur


def create_folded_fp32_model(
    raw_model: nn.Module,
    folded_params: FoldedParameterSet | None = None,
) -> nn.Module:
    """Clone model, fold all BatchNorms into Conv/Linear weights & biases, replace BNs with Identity."""
    model = copy.deepcopy(raw_model).eval()
    for layer_name, bn_name in _find_bn_pairs(model):
        layer = _get_submodule(model, layer_name)
        bn = _get_submodule(model, bn_name)
        w_fold, b_fold = _fold_bn_into_layer(layer, bn)

        if folded_params is not None and layer_name in folded_params.layers:
            # Verify consistency against params/ on disk, then copy exact params/ values.
            disk_w = torch.from_numpy(folded_params.layers[layer_name].weight).to(w_fold.device)
            disk_b = torch.from_numpy(folded_params.layers[layer_name].bias).to(b_fold.device)
            max_w_diff = (w_fold - disk_w).abs().max().item()
            max_b_diff = (b_fold - disk_b).abs().max().item()
            if max_w_diff > 1e-4 or max_b_diff > 1e-4:
                raise ValueError(
                    f"BN-folded mismatch for {layer_name}: w_diff={max_w_diff:.3e}, b_diff={max_b_diff:.3e}"
                )
            w_fold, b_fold = disk_w, disk_b

        with torch.no_grad():
            layer.weight.copy_(w_fold)
            if layer.bias is None:
                layer.bias = nn.Parameter(b_fold.clone(), requires_grad=False)
            else:
                layer.bias.copy_(b_fold)
        _set_submodule_attr(model, bn_name, nn.Identity())
    return model


def load_folded_params(
    params_dir: Path,
    raw_model: nn.Module | None = None,
) -> FoldedParameterSet:
    """Load all 33 BN-folded Conv/Linear layers and prompts from params/."""
    if not params_dir.is_dir():
        raise FileNotFoundError(f"Missing params directory: {params_dir}")

    raw_tensors: dict[str, tuple[np.ndarray, str]] = {}
    for entry in sorted(params_dir.iterdir()):
        if not entry.is_dir() or not (entry / "info.txt").is_file():
            continue
        name, arr, fused_bn = read_param_tensor(entry)
        raw_tensors[name] = (arr, fused_bn)

    module_map = dict(raw_model.named_modules()) if raw_model is not None else {}

    layers: dict[str, FoldedLayerParams] = {}
    for full_name, (w_arr, fused_bn) in raw_tensors.items():
        if not full_name.endswith(".weight"):
            continue
        layer_key = full_name.removeprefix("model.").removesuffix(".weight")
        bias_key = full_name.removesuffix(".weight") + ".bias"
        if bias_key in raw_tensors:
            b_arr = raw_tensors[bias_key][0]
        else:
            b_arr = np.zeros(w_arr.shape[0], dtype=np.float32)

        mod = module_map.get(layer_key)
        if mod is not None:
            if isinstance(mod, nn.Conv2d):
                op_type = "Conv2d"
                ks, st, pad, dil, grp = (
                    tuple(mod.kernel_size),
                    tuple(mod.stride),
                    tuple(mod.padding),
                    tuple(mod.dilation),
                    int(mod.groups),
                )
            elif isinstance(mod, nn.Conv1d):
                op_type = "Conv1d"
                ks, st, pad, dil, grp = (
                    tuple(mod.kernel_size),
                    tuple(mod.stride),
                    tuple(mod.padding),
                    tuple(mod.dilation),
                    int(mod.groups),
                )
            elif isinstance(mod, nn.Linear):
                op_type = "Linear"
                ks = st = pad = dil = ()
                grp = 1
            else:
                raise TypeError(f"Unsupported module type for {layer_key}: {type(mod)}")
        else:
            if w_arr.ndim == 4:
                op_type = "Conv2d"
                ks = tuple(w_arr.shape[2:])
                st = (1, 1)
                pad = (ks[0] // 2, ks[1] // 2)
                dil = (1, 1)
                grp = 1
            elif w_arr.ndim == 3:
                op_type = "Conv1d"
                ks = (w_arr.shape[2],)
                st = (1,)
                pad = (ks[0] // 2,)
                dil = (1,)
                grp = 1
            elif w_arr.ndim == 2:
                op_type = "Linear"
                ks = st = pad = dil = ()
                grp = 1
            else:
                raise ValueError(f"Unexpected weight ndim={w_arr.ndim} for {layer_key}")

        input_type = "continuous" if layer_key in CONTINUOUS_INPUT_LAYERS else "spike"
        layers[layer_key] = FoldedLayerParams(
            name=layer_key,
            op_type=op_type,
            weight=w_arr,
            bias=b_arr,
            input_type=input_type,
            kernel_size=ks,
            stride=st,
            padding=pad,
            dilation=dil,
            groups=grp,
            fused_bn_name=fused_bn,
        )

    prompts: dict[str, np.ndarray] = {}
    for pname in PROMPT_PARAM_NAMES:
        if pname in raw_tensors:
            prompts[pname] = raw_tensors[pname][0]

    return FoldedParameterSet(layers=layers, prompts=prompts)


def inspect_lif_nodes(model: nn.Module) -> dict[str, dict[str, Any]]:
    """Extract metadata for every MultiStepLIFNode in the model."""
    lifs: dict[str, dict[str, Any]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, MultiStepLIFNode):
            lifs[name] = {
                "v_threshold": float(mod.v_threshold),
                "v_reset": float(mod.v_reset) if mod.v_reset is not None else None,
                "tau": float(mod.tau),
                "decay_input": bool(mod.decay_input),
                "detach_reset": bool(mod.detach_reset),
            }
    return lifs


def build_rafdb_loader(
    data_dir: Path,
    split: str,
    input_size: int = 224,
    batch_size: int = 16,
    max_samples: int = 0,
    num_workers: int = 4,
    seed: int = 42,
) -> tuple[DataLoader, int]:
    """Create deterministic evaluation/calibration DataLoader for Raf-df/{train,val,test}."""
    split_dir = Path(data_dir) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing dataset split directory: {split_dir}")

    transform = transforms.Compose(
        [
            transforms.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    dataset = datasets.ImageFolder(str(split_dir), transform=transform)
    total_len = len(dataset)

    if max_samples and 0 < max_samples < total_len:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(total_len, size=max_samples, replace=False)).tolist()
        ds: Any = Subset(dataset, indices)
    else:
        ds = dataset

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, len(ds)


@torch.no_grad()
def two_pass_forward_fp32(
    model: nn.Module,
    images: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact two-pass SpiLiFormer forward with reset_net between passes."""
    functional.reset_net(model)
    logits1, feedback, intermediate = model(images)
    functional.reset_net(model)
    logits2 = model(intermediate, second_forward=feedback)
    functional.reset_net(model)
    return logits1, logits2
