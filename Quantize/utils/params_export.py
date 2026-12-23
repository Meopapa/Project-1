#!/usr/bin/env python3
"""Export tensors from an ONNX model or PyTorch checkpoint to params/<name>/.

Each tensor directory contains tensor.bin (contiguous raw tensor bytes) and
info.txt (key, shape, count, value range, and dtype).

Examples:
  python utils/params_export.py model/spiliformer.onnx
  python utils/params_export.py model/checkpoint-best.pth
"""

from __future__ import annotations

import argparse
import numpy as np
import re
import shutil
import sys
from pathlib import Path

# Running either script from utils/ puts this directory on sys.path. Since it
# contains onnx.py, that path can shadow the installed `onnx` package.
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:] = [
    entry for entry in sys.path
    if Path(entry or ".").resolve() != SCRIPT_DIR
]

import torch


def read_state(path: Path) -> dict[str, torch.Tensor]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # older supported PyTorch releases
        checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "model_state_dict", "net"):
            if isinstance(checkpoint.get(key), dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint {path} does not contain a state dictionary")
    state = {
        str(name).removeprefix("module."): value
        for name, value in checkpoint.items()
        if isinstance(value, torch.Tensor)
    }
    if not state:
        raise ValueError(f"No tensor parameters found in {path}")
    return state


def read_onnx_initializers(path: Path) -> tuple[dict[str, object], dict[str, str]]:
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError as exc:
        raise RuntimeError("Reading .onnx files requires the 'onnx' Python package") from exc
    graph = onnx.load(str(path), load_external_data=True)
    state = {item.name: numpy_helper.to_array(item) for item in graph.graph.initializer}
    producers = {name: node for node in graph.graph.node for name in node.output}
    fused_from: dict[str, str] = {}
    removed_bn_values: set[str] = set()
    fused_count = 0

    for bn in (node for node in graph.graph.node if node.op_type == "BatchNormalization"):
        previous = producers.get(bn.input[0])
        linear_axis = 0
        if previous is not None and previous.op_type == "Transpose":
            previous = producers.get(previous.input[0])
            linear_axis = 0  # Decoder BN follows the transposed Linear output.

        if previous is None or previous.op_type not in {"Conv", "MatMul", "Gemm"}:
            raise ValueError(
                f"Cannot fuse BatchNormalization node {bn.name}: "
                "its input is not directly produced by Conv/Linear (optionally Transpose)."
            )

        weight_input = previous.input[1]
        weight_node = producers.get(weight_input)
        if previous.op_type in {"MatMul", "Gemm"} and weight_node is not None:
            if weight_node.op_type == "Transpose":
                weight_name = weight_node.input[0]
                linear_axis = 0
            else:
                weight_name = weight_input
                if previous.op_type == "Gemm":
                    trans_b = next((a.i for a in previous.attribute if a.name == "transB"), 0)
                    linear_axis = 0 if trans_b else 1
                else:
                    linear_axis = 1
        else:
            weight_name = weight_input
            if previous.op_type == "Gemm":
                trans_b = next((a.i for a in previous.attribute if a.name == "transB"), 0)
                linear_axis = 0 if trans_b else 1

        required = list(bn.input[1:5])
        if len(required) != 4 or any(name not in state for name in required):
            raise ValueError(f"BatchNormalization node {bn.name} is missing initializer parameters")
        if weight_name not in state:
            raise ValueError(f"Weight initializer {weight_name!r} for {previous.name} was not found")

        gamma, beta, mean, variance = (np.asarray(state[name]) for name in required)
        epsilon = next((a.f for a in bn.attribute if a.name == "epsilon"), 1e-5)
        scale = gamma.astype(np.float32) / np.sqrt(variance.astype(np.float32) + epsilon)
        weight = np.asarray(state[weight_name])

        if previous.op_type == "Conv":
            axis = 0
            bias_name = previous.input[2] if len(previous.input) > 2 else ""
        else:
            axis = linear_axis
            bias_name = previous.input[2] if previous.op_type == "Gemm" and len(previous.input) > 2 else ""
        if weight.shape[axis] != scale.size:
            raise ValueError(
                f"Cannot fuse {bn.name}: weight {weight_name} has shape {weight.shape}, "
                f"but BatchNorm has {scale.size} channels"
            )

        broadcast_shape = [1] * weight.ndim
        broadcast_shape[axis] = scale.size
        fused_weight = weight.astype(np.float32) * scale.reshape(broadcast_shape)
        if bias_name and bias_name in state:
            bias = np.asarray(state[bias_name]).astype(np.float32)
        else:
            bias = np.zeros(scale.size, dtype=np.float32)
            bias_name = weight_name.rsplit(".", 1)[0] + ".bias"
        fused_bias = (bias - mean.astype(np.float32)) * scale + beta.astype(np.float32)

        state[weight_name] = fused_weight.astype(weight.dtype)
        state[bias_name] = fused_bias.astype(beta.dtype)
        fused_from[weight_name] = bn.name
        fused_from[bias_name] = bn.name
        removed_bn_values.update(required)
        fused_count += 1

    for name in removed_bn_values:
        state.pop(name, None)
    print(f"Folded {fused_count} BatchNormalization layers into Conv/Linear weights and biases")
    return state, fused_from


def safe_name(name: str) -> str:
    # Dots are useful in the readable key, but directories are safer than a
    # single long filename and prevent keys from escaping the output folder.
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._") or "tensor"


def values_as_text(value: object, is_torch_tensor: bool) -> str:
    """Render every element, including scalars and large multidimensional arrays."""
    if is_torch_tensor:
        tensor = value.detach().cpu()
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.float()
        array = tensor.numpy()
    else:
        array = np.asarray(value)
    return np.array2string(
        array,
        threshold=np.inf,
        max_line_width=120,
        separator=", ",
        suppress_small=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("params"))
    parser.add_argument("--clean", action="store_true", help="remove old tensor folders in the output directory first")
    args = parser.parse_args()

    source = args.checkpoint
    if source.suffix.lower() == ".onnx":
        state, fused_from = read_onnx_initializers(source)
    else:
        state = read_state(source)
        fused_from = {}
    if not state:
        raise ValueError(f"No parameter tensors found in {source}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for entry in args.output_dir.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry)
            elif entry.is_file():
                entry.unlink()
    used_dirs: set[str] = set()
    for name, tensor in state.items():
        folder = safe_name(name)
        if folder in used_dirs:
            raise ValueError(f"Parameter names map to the same output folder: {name}")
        used_dirs.add(folder)
        destination = args.output_dir / folder
        destination.mkdir(parents=True, exist_ok=True)

        is_torch_tensor = isinstance(tensor, torch.Tensor)
        if is_torch_tensor:
            value = tensor.detach().cpu().contiguous()
            raw_bytes = value.reshape(-1).view(torch.uint8).numpy().tobytes()
            shape = tuple(value.shape)
            count = value.numel()
            datatype = str(value.dtype)
            min_value = value.min().item() if count and not value.is_complex() else None
            max_value = value.max().item() if count and not value.is_complex() else None
            if count and value.is_complex():
                min_value, max_value = value.abs().min().item(), value.abs().max().item()
                range_note = " (magnitude)"
            else:
                range_note = ""
        else:
            # ONNX initializers are numpy arrays. tobytes() preserves the
            # exact stored dtype, including ONNX bfloat16 representations.
            value = tensor
            raw_bytes = value.tobytes(order="C")
            shape = tuple(value.shape)
            count = int(value.size)
            datatype = str(value.dtype)
            if count:
                min_value, max_value = value.min().item(), value.max().item()
            else:
                min_value = max_value = None
            range_note = ""
        (destination / "tensor.bin").write_bytes(raw_bytes)

        if count == 0:
            smallest = biggest = "N/A (empty tensor)"
        else:
            smallest = f"{min_value}{range_note}"
            biggest = f"{max_value}{range_note}"
        info_text = (
            f"Name: {name}\n"
            f"Shape: {shape}\n"
            f"Number of parameters: {count}\n"
            f"Smallest parameter: {smallest}\n"
            f"Biggest parameter: {biggest}\n"
            f"Datatype: {datatype}\n"
            + (f"Fused BatchNorm: {fused_from[name]}\n" if name in fused_from else "")
            + "\nValues:\n"
            + f"{values_as_text(tensor, is_torch_tensor)}\n"
        )
        (destination / "info.txt").write_text(info_text, encoding="utf-8")
    print(f"Exported {len(state)} tensors to {args.output_dir}")


if __name__ == "__main__":
    main()
