"""Probe the original attention paths on CPU. No images, checkpoints or downloads.

Run from the repository root with python -m experiments.check_attention.
These tests describe the published implementation at f6a0c86. They intentionally
flag a future change in behaviour so the analysis can be revisited.
"""
import torch

from src.models.resnet_baseline import (
    AttentionClassifier, ResNet18_4ch, SpatialFocusing, TemporalAggregation,
)
from experiments.ensemble_train import Net


@torch.no_grad()
def inspect_path(model, channels):
    model.eval()
    # A different integer at every (step, channel, row, column) makes any
    # permutation detectable, even when the output shapes look identical.
    x = torch.arange(20 * channels * 32 * 32, dtype=torch.float32)
    x = x.view(1, 20, channels, 32, 32)
    captured = {}

    def before_temporal(module, inputs):
        captured["tokens"] = inputs[0].clone()

    hook = model.temporal.attn_blocks.register_forward_pre_hook(before_temporal)
    try:
        logits = model(x)
    finally:
        hook.remove()
    if logits.shape != (1, 2) or not torch.isfinite(logits).all():
        raise AssertionError("Invalid classifier output")
    actual = captured["tokens"]
    intended = x.permute(0, 3, 4, 1, 2).reshape(1024, 20, channels)
    torch.testing.assert_close(intended[0], x[0, :, :, 0, 0])
    if actual.shape != intended.shape or torch.equal(actual, intended):
        raise AssertionError("Revisit the temporal layout analysis")
    print(f"C={channels}  first token, actual   {actual[0, 0].int().tolist()}")
    print(f"     first token, expected {intended[0, 0].int().tolist()}")

    inputs = torch.randn(2, 20, 32, 32)
    inputs[1, :, 0, 0] += 100
    weights = model.spatial(inputs)
    torch.testing.assert_close(weights, torch.full((2, 32, 32, 1), 1 / 1024),
                               rtol=0, atol=1e-7)
    print(f"     spatial min={weights.min():.9f}, max={weights.max():.9f}")


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    single = AttentionClassifier(
        TemporalAggregation(T=20, D=4, num_heads=4, num_layers=2),
        SpatialFocusing(H=32, W=32, D=1, num_heads=1, num_layers=2),
        ResNet18_4ch(num_classes=2),
    )
    inspect_path(single, 4)
    inspect_path(Net(8), 8)


if __name__ == "__main__":
    main()
