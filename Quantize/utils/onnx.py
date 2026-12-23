#!/usr/bin/env python3
"""Export a SpiLiFormer checkpoint to ONNX with descriptive graph names.

Example:
  python utils/onnx.py model/checkpoint-best.pth --model SpiLiFormer_Custom \
      --embed-dim 256 --depth 4 --num-heads 4 --num-classes 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# This file is itself named ``onnx.py``. When executed by path, Python puts
# utils/ first on sys.path, which can make ``import onnx`` resolve to this
# script instead of the installed ONNX package. Remove that shadowing path;
# PROJECT_ROOT below is added explicitly for the project's model imports.
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:] = [
    entry for entry in sys.path
    if Path(entry or ".").resolve() != SCRIPT_DIR
]

import torch
from spikingjelly.clock_driven import functional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
# Quantize contains the model file but relies on the project's shared `util`
# package, which is kept in the RAF-DB experiment tree alongside this folder.
for dependency_root in (
    PROJECT_ROOT.parent / "server/raf_df_experiments/imagetnet_1k",
    PROJECT_ROOT.parent / "SpilLit/SpiLiFormer/imagetnet_1k",
):
    if (dependency_root / "util/factory.py").is_file():
        sys.path.insert(0, str(dependency_root))
        break

from model.spiliformer import build_model


def checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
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
    state = {}
    for key, value in checkpoint.items():
        if isinstance(value, torch.Tensor):
            clean_key = key.removeprefix("module.")
            state[clean_key] = value
    if not state:
        raise ValueError(f"No tensor parameters found in {path}")
    return state


class NamedOutputs(torch.nn.Module):
    """Give ONNX output values stable, meaningful names."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, images):
        logits, feedback, features = self.model(images)
        return (logits, *tuple(feedback), features)


class SecondPassOutputs(torch.nn.Module):
    """Export the feedback-conditioned second pass as a separate graph."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, stage3_features, *feedback):
        return self.model(stage3_features, second_forward=list(feedback))


def annotate_onnx(path: Path, description: str, properties: dict[str, str], boundaries: set[str]) -> None:
    import onnx

    graph = onnx.load(str(path))
    graph.graph.doc_string = description
    del graph.metadata_props[:]
    for key, value in properties.items():
        item = graph.metadata_props.add()
        item.key, item.value = key, value

    used = set()
    for node in graph.graph.node:
        scope = node.name or (node.input[0] if node.input else "model")
        safe_scope = "_".join(part for part in scope.replace("/", ".").split(".") if part)
        base = f"{safe_scope}_{node.op_type}" if safe_scope else node.op_type
        name, suffix = base, 1
        while name in used:
            name, suffix = f"{base}_{suffix}", suffix + 1
        node.name = name
        used.add(name)
        for output_index, value in enumerate(node.output):
            if value in boundaries:
                continue
            value_info_name = f"{name}_out{output_index}"
            for candidate in graph.graph.node:
                for index, item in enumerate(candidate.input):
                    if item == value:
                        candidate.input[index] = value_info_name
                for index, item in enumerate(candidate.output):
                    if item == value:
                        candidate.output[index] = value_info_name
            for collection in (graph.graph.input, graph.graph.output, graph.graph.value_info):
                for info in collection:
                    if info.name == value:
                        info.name = value_info_name
    onnx.save(graph, str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--model", choices=("SpiLiFormer_Custom", "SpiLiFormer_10_768"), default="SpiLiFormer_Custom")
    parser.add_argument("--output", type=Path, default=Path("model/spiliformer.onnx"))
    parser.add_argument("--second-output", type=Path)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--time-steps", type=int, default=4)
    parser.add_argument("--num-classes", type=int)
    parser.add_argument("--embed-dim", type=int)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--num-heads", type=int)
    parser.add_argument("--mlp-ratio", type=float)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    if args.input_size % 16:
        parser.error("--input-size must be divisible by 16")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    defaults = (1000, 768, 10, 12, 4) if args.model == "SpiLiFormer_10_768" else (7, 256, 4, 4, 4)
    args.num_classes = args.num_classes if args.num_classes is not None else defaults[0]
    args.embed_dim = args.embed_dim if args.embed_dim is not None else defaults[1]
    args.depth = args.depth if args.depth is not None else defaults[2]
    args.num_heads = args.num_heads if args.num_heads is not None else defaults[3]
    args.mlp_ratio = args.mlp_ratio if args.mlp_ratio is not None else defaults[4]

    model = build_model(
        args.model, T=args.time_steps, num_classes=args.num_classes,
        input_size=args.input_size, backend="torch", embed_dim=args.embed_dim,
        depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
    )
    missing, unexpected = model.load_state_dict(checkpoint_state(args.checkpoint), strict=False)
    if missing or unexpected:
        print(f"Checkpoint load: {len(missing)} missing, {len(unexpected)} unexpected keys")
        if missing:
            print("  missing:", ", ".join(missing[:12]))
        if unexpected:
            print("  unexpected:", ", ".join(unexpected[:12]))
    model.eval()
    wrapper = NamedOutputs(model).eval()
    second_wrapper = SecondPassOutputs(model).eval()
    sample = torch.zeros(args.batch_size, 3, args.input_size, args.input_size)
    second_output = args.second_output or args.output.with_name(
        f"{args.output.stem}_second_pass{args.output.suffix}"
    )

    # Give each graph node a unique name derived from its module path and op,
    # then name every produced tensor from its producer. PyTorch supplies the
    # stage/block/module scope; this pass makes node and value names explicit.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper, sample, str(args.output), export_params=True,
        # Preserve original weight/bias initializers instead of folding
        # BatchNorm parameters into convolution weights. params_export.py can
        # then report each original parameter separately from the ONNX file.
        opset_version=args.opset, do_constant_folding=False,
        input_names=["input_images"],
        output_names=["class_logits"]
        + [f"stage3_block_feedback_{i}" for i in range(args.depth - 3)]
        + ["stage3_intermediate_features"],
        # Spatial dimensions stay fixed because this architecture uses the
        # configured image size in its reshape operations.
        dynamic_axes={
            "input_images": {0: "batch"},
            "class_logits": {0: "batch"},
            **{f"stage3_block_feedback_{i}": {1: "batch"} for i in range(args.depth - 3)},
            "stage3_intermediate_features": {1: "batch"},
        },
        dynamo=False,
    )

    # The second pass consumes the intermediate stage-3 feature map and one
    # feedback tensor for each stage-3 block, matching model.forward(...,
    # second_forward=...).
    # LIF modules retain membrane state between forwards. Clear the state left
    # by tracing the first graph before tracing the second graph.
    functional.reset_net(model)
    feature_size = args.input_size // 16
    feature_sample = torch.zeros(
        args.time_steps, args.batch_size, args.embed_dim, feature_size, feature_size
    )
    feedback_samples = tuple(
        torch.zeros(
            args.time_steps, args.batch_size, feature_size * feature_size, args.embed_dim
        )
        for _ in range(args.depth - 3)
    )
    feedback_input_names = [
        f"stage3_block_feedback_{i}" for i in range(args.depth - 3)
    ]
    second_output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        second_wrapper, (feature_sample, *feedback_samples), str(second_output),
        export_params=True, opset_version=args.opset, do_constant_folding=False,
        input_names=["stage3_intermediate_features", *feedback_input_names],
        output_names=["second_pass_class_logits"],
        dynamic_axes={
            "stage3_intermediate_features": {1: "batch"},
            **{name: {1: "batch"} for name in feedback_input_names},
            "second_pass_class_logits": {0: "batch"},
        },
        dynamo=False,
    )

    # ONNX node names are overwritten with unique names that include the
    # owning stage/block/module path where the exporter recorded it. Tensor
    # value names are unique as well; graph inputs/outputs keep the names above.
    try:
        import onnx
        first_description = (
            "SpiLiFormer export. Input: input_images [batch, 3, height, width] "
            f"(height=width={args.input_size}). Outputs: class_logits [batch, classes], "
            "stage3_block_feedback_i [time, batch, tokens, channels], and "
            "stage3_intermediate_features [time, batch, channels, height, width]."
        )
        first_properties = {
            "model": args.model,
            "input": f"input_images: float32[batch, 3, {args.input_size}, {args.input_size}]",
            "outputs": "class_logits; stage3_block_feedback_i; stage3_intermediate_features",
            "time_steps": str(args.time_steps),
            "num_classes": str(args.num_classes),
        }
        annotate_onnx(
            args.output, first_description, first_properties,
            {"input_images", "class_logits", "stage3_intermediate_features", *feedback_input_names},
        )
        second_description = (
            "SpiLiFormer feedback-conditioned second pass. Inputs: "
            "stage3_intermediate_features [time, batch, channels, height, width] and "
            "stage3_block_feedback_i [time, batch, tokens, channels]. "
            "Output: second_pass_class_logits [batch, classes]."
        )
        second_properties = {
            "model": args.model,
            "pass": "feedback-conditioned second pass",
            "inputs": "stage3_intermediate_features; stage3_block_feedback_i",
            "output": "second_pass_class_logits",
            "time_steps": str(args.time_steps),
            "num_classes": str(args.num_classes),
        }
        annotate_onnx(
            second_output, second_description, second_properties,
            {"stage3_intermediate_features", "second_pass_class_logits", *feedback_input_names},
        )
    except ImportError:
        print("onnx package unavailable: exported graphs retain PyTorch-generated internal value names")
    print(f"Wrote {args.output}")
    print(f"Wrote {second_output}")


if __name__ == "__main__":
    main()
