import os
from typing import Optional
import yaml
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from timm.layers import trunc_normal_
from transformers import ViTMAEModel, AutoModel

from ecg.constants import (
    ECGEncoderType,
    ECGCheckpoint,
    ECGTokens,
    AdapterType,
    OTIS_V2_CHKPT,
    HUBERT_MODELS,
)
from ecg.otis_v2 import models_encoder
from ecg.lora_utils import OtisLoRAInjector, HubertLoRAInjector, PROJS
from ecg.utils import ECGTransformHubert, ECGTransform
from non_invasive_fusion.constants import HyperNetLayerSelectionStrategy
from ecg.encoder import ECGEncoder

BS = 2
MODULES = 3
RANK = 64

ENCODER_CONFIGS_TO_TEST = [
    (ECGEncoderType.OTIS_V2, "base"),
    (ECGEncoderType.HUBERT, "small"),
]

_CACHE = {}


def get_layers_and_dim(encoder_type: ECGEncoderType, size: str):
    if encoder_type == ECGEncoderType.HUBERT:
        info = HUBERT_MODELS[size]
        return info["layers"], info["embed_dim"]
    # OTIS_V2 base
    return 12, 192


def preprocess_ecg(encoder_type, x):
    if encoder_type == ECGEncoderType.OTIS_V2:
        transform = ECGTransform()
        return torch.stack([transform(ecg) for ecg in x]).float()
    else:
        transform = ECGTransformHubert()
        return torch.stack([transform(ecg, fs=500) for ecg in x]).float()


def forward(encoder, encoder_type, x, A=None, B=None, scalling=1.0, preprocess=True):
    if preprocess:
        x = preprocess_ecg(encoder_type, x)

    if A is not None and B is not None:
        return encoder.forward_with_adapters(x, scalling=scalling, A=A, B=B)
    return encoder(x)


def create_model_and_input(
    encoder_type,
    size="base",
    layer_selection_strategy=HyperNetLayerSelectionStrategy.ALL,
):
    cfg = OmegaConf.create({
        'encoder_type': encoder_type,
        'size': size,
        'seconds': 10,
        'tokens_to_use': ECGTokens.CLS,
        'checkpoint': ECGCheckpoint.DEFAULT,
        'freeze': True,
    })
    adapters_cfg = OmegaConf.create({
        'type': AdapterType.LORA,
        'layer_selection_strategy': layer_selection_strategy,
    })
    ecg_encoder = ECGEncoder(cfg=cfg, adapters_cfg=adapters_cfg)
    ecg_encoder.eval()
    torch.manual_seed(42)
    x = torch.rand(BS, 1, 12, 5000)
    return ecg_encoder, x


def get_cached_model_and_preprocessed_input(encoder_type, size):
    key = (encoder_type, size)
    if key not in _CACHE:
        encoder, x_raw = create_model_and_input(encoder_type, size, HyperNetLayerSelectionStrategy.ALL)
        x = preprocess_ecg(encoder_type, x_raw)
        _CACHE[key] = (encoder, x)
    return _CACHE[key]


def _add_delta_to_slots(injector, delta_single: torch.Tensor, scaling: float = 1.0):
    """Temporarily add scaling * delta_single (L, 3, D, D) into base Linear weights and return backups."""
    orig_weights = []
    with torch.no_grad():
        if isinstance(injector, OtisLoRAInjector):
            for l_idx, slot in enumerate(injector.slots):
                w = slot.base.weight
                orig_weights.append((w, w.data.clone()))
                w.add_(scaling * delta_single[l_idx].flatten(0, 1))
        else:
            for l_idx, row in enumerate(injector.slots):
                for m_idx, slot in enumerate(row):
                    w = slot.base.weight
                    orig_weights.append((w, w.data.clone()))
                    w.add_(scaling * delta_single[l_idx, m_idx])
    return orig_weights


def test_beta_zero():
    """When B = 0 and A != 0, LoRA output must equal base encoder output."""
    for encoder_type, size in ENCODER_CONFIGS_TO_TEST:
        encoder, x = get_cached_model_and_preprocessed_input(encoder_type, size)
        L, D = get_layers_and_dim(encoder_type, size)

        A = torch.rand(BS, L, MODULES, D, RANK)
        B = torch.zeros(BS, L, MODULES, RANK, D)

        y = forward(encoder, encoder_type, x=x, A=A, B=B, preprocess=False)
        y_base = forward(encoder, encoder_type, x=x, preprocess=False)
        assert (y_base == y).all(), f"test_beta_zero failed for {encoder_type} ({size})"


def test_alpha_zero():
    """When A = 0 and B != 0, LoRA output must equal base encoder output."""
    for encoder_type, size in ENCODER_CONFIGS_TO_TEST:
        encoder, x = get_cached_model_and_preprocessed_input(encoder_type, size)
        L, D = get_layers_and_dim(encoder_type, size)

        A = torch.zeros(BS, L, MODULES, D, RANK)
        B = torch.rand(BS, L, MODULES, RANK, D)

        y = forward(encoder, encoder_type, x=x, A=A, B=B, preprocess=False)
        y_base = forward(encoder, encoder_type, x=x, preprocess=False)
        assert (y_base == y).all(), f"test_alpha_zero failed for {encoder_type} ({size})"


def test_scaling_zero():
    """When scalling = 0 (even after a non-zero call), output must equal base output."""
    for encoder_type, size in ENCODER_CONFIGS_TO_TEST:
        encoder, x = get_cached_model_and_preprocessed_input(encoder_type, size)
        L, D = get_layers_and_dim(encoder_type, size)

        A = torch.randn(BS, L, MODULES, D, RANK) * 0.1
        B = torch.randn(BS, L, MODULES, RANK, D) * 0.1

        y_base = forward(encoder, encoder_type, x=x, preprocess=False)
        _ = forward(encoder, encoder_type, x=x, A=A, B=B, scalling=1.0, preprocess=False)
        y_zero_scale = forward(encoder, encoder_type, x=x, A=A, B=B, scalling=0.0, preprocess=False)
        assert (y_base == y_zero_scale).all(), f"test_scaling_zero failed for {encoder_type} ({size})"


def test_non_zero_adapter_effect():
    """When A != 0, B != 0, and scalling != 0, output must differ from base output."""
    for encoder_type, size in ENCODER_CONFIGS_TO_TEST:
        encoder, x = get_cached_model_and_preprocessed_input(encoder_type, size)
        L, D = get_layers_and_dim(encoder_type, size)

        A = torch.randn(BS, L, MODULES, D, RANK) * 0.1
        B = torch.randn(BS, L, MODULES, RANK, D) * 0.1

        y_base = forward(encoder, encoder_type, x=x, preprocess=False)
        y_lora = forward(encoder, encoder_type, x=x, A=A, B=B, scalling=1.0, preprocess=False)
        assert not torch.allclose(y_base, y_lora), f"LoRA had no effect for {encoder_type} ({size})"


def test_state_cleanup_no_leakage():
    """After forward_with_adapters, a plain forward pass must not retain previous adapter weights."""
    for encoder_type, size in ENCODER_CONFIGS_TO_TEST:
        encoder, x = get_cached_model_and_preprocessed_input(encoder_type, size)
        L, D = get_layers_and_dim(encoder_type, size)

        y_base_before = forward(encoder, encoder_type, x=x, preprocess=False)

        A = torch.randn(BS, L, MODULES, D, RANK) * 0.1
        B = torch.randn(BS, L, MODULES, RANK, D) * 0.1
        _ = forward(encoder, encoder_type, x=x, A=A, B=B, scalling=1.0, preprocess=False)

        y_base_after = forward(encoder, encoder_type, x=x, preprocess=False)
        assert (y_base_before == y_base_after).all(), f"Adapter state leaked for {encoder_type} ({size})"


def test_batch_independence():
    """Per-sample adapters (A[b], B[b]) must only affect sample b with no cross-sample interference."""
    for encoder_type, size in ENCODER_CONFIGS_TO_TEST:
        encoder, x = get_cached_model_and_preprocessed_input(encoder_type, size)
        L, D = get_layers_and_dim(encoder_type, size)

        A = torch.randn(BS, L, MODULES, D, RANK) * 0.1
        B = torch.randn(BS, L, MODULES, RANK, D) * 0.1

        y_batch = forward(encoder, encoder_type, x=x, A=A, B=B, scalling=1.0, preprocess=False)
        y_0 = forward(encoder, encoder_type, x=x[0:1], A=A[0:1], B=B[0:1], scalling=1.0, preprocess=False)
        y_1 = forward(encoder, encoder_type, x=x[1:2], A=A[1:2], B=B[1:2], scalling=1.0, preprocess=False)

        assert torch.allclose(y_batch[0:1], y_0, atol=1e-5), f"Sample 0 batch mismatch for {encoder_type} ({size})"
        assert torch.allclose(y_batch[1:2], y_1, atol=1e-5), f"Sample 1 batch mismatch for {encoder_type} ({size})"


def test_equivalence_to_merged_weights():
    """Low-rank (A, B) forward pass must match manually adding scaling * (A @ B) to base Linear weights."""
    scaling = 0.5
    for encoder_type, size in ENCODER_CONFIGS_TO_TEST:
        encoder, x_all = get_cached_model_and_preprocessed_input(encoder_type, size)
        x = x_all[0:1]  # single sample
        L, D = get_layers_and_dim(encoder_type, size)

        A = torch.randn(1, L, MODULES, D, RANK) * 0.05
        B = torch.randn(1, L, MODULES, RANK, D) * 0.05
        delta = A @ B  # (1, L, 3, D, D)

        # 1. Low-rank (A, B) forward
        y_lora = forward(encoder, encoder_type, x=x, A=A, B=B, scalling=scaling, preprocess=False)

        # 2. Manually merge scaling * delta into base Linear weights
        orig_weights = _add_delta_to_slots(encoder.encoder, delta[0], scaling=scaling)
        try:
            y_merged = forward(encoder, encoder_type, x=x, preprocess=False)
        finally:
            with torch.no_grad():
                for w, orig in orig_weights:
                    w.copy_(orig)

        assert torch.allclose(y_merged, y_lora, atol=1e-4), (
            f"Merged vs low-rank (A, B) mismatch for {encoder_type} ({size}): max_diff={(y_merged - y_lora).abs().max().item()}"
        )


def test_gradient_flow_and_frozen_backbone():
    """Gradients must flow to both A and B while all base encoder parameters remain frozen with no grad."""
    for encoder_type, size in ENCODER_CONFIGS_TO_TEST:
        encoder, x = get_cached_model_and_preprocessed_input(encoder_type, size)
        L, D = get_layers_and_dim(encoder_type, size)

        A = (torch.randn(BS, L, MODULES, D, RANK) * 0.05).requires_grad_(True)
        B = (torch.randn(BS, L, MODULES, RANK, D) * 0.05).requires_grad_(True)

        y = forward(encoder, encoder_type, x=x, A=A, B=B, scalling=1.0, preprocess=False)
        loss = y.sum()
        loss.backward()

        assert A.grad is not None and A.grad.abs().sum() > 0, f"No gradient for A in {encoder_type} ({size})"
        assert B.grad is not None and B.grad.abs().sum() > 0, f"No gradient for B in {encoder_type} ({size})"

        for name, param in encoder.named_parameters():
            assert not param.requires_grad, f"Base param {name} has requires_grad=True in {encoder_type} ({size})"
            assert param.grad is None, f"Base param {name} received gradient in {encoder_type} ({size})"


def test_layer_selection_strategy():
    """LoRAInjector must support LAST and custom layer lists on both OTIS and HuBERT."""
    for encoder_type, size in ENCODER_CONFIGS_TO_TEST:
        _, x_all = get_cached_model_and_preprocessed_input(encoder_type, size)
        x = x_all[0:1]
        L, D = get_layers_and_dim(encoder_type, size)

        for strategy, expected_layers in [
            (HyperNetLayerSelectionStrategy.LAST, [L - 1]),
            ([1, 4], [1, 4]),
        ]:
            encoder, _ = create_model_and_input(encoder_type, size=size, layer_selection_strategy=strategy)
            num_selected = len(expected_layers)

            A = torch.randn(1, num_selected, MODULES, D, RANK) * 0.05
            B = torch.randn(1, num_selected, MODULES, RANK, D) * 0.05
            delta = A @ B

            y_lora = forward(encoder, encoder_type, x=x, A=A, B=B, scalling=1.0, preprocess=False)

            orig_weights = _add_delta_to_slots(encoder.encoder, delta[0], scaling=1.0)
            try:
                y_merged = forward(encoder, encoder_type, x=x, preprocess=False)
            finally:
                with torch.no_grad():
                    for w, orig in orig_weights:
                        w.copy_(orig)

            assert encoder.encoder.layers == expected_layers, f"Layer mismatch for {encoder_type} ({strategy})"
            assert torch.allclose(y_merged, y_lora, atol=1e-4), f"Failed for {encoder_type} with strategy={strategy}"

            # Passing wrong number of layers must raise ValueError
            bad_A = torch.randn(1, num_selected + 1, MODULES, D, RANK)
            bad_B = torch.randn(1, num_selected + 1, MODULES, RANK, D)
            with pytest.raises(ValueError):
                forward(encoder, encoder_type, x=x, A=bad_A, B=bad_B, scalling=1.0, preprocess=False)


if __name__ == '__main__':
    print("Running test_beta_zero...")
    test_beta_zero()
    print("Running test_alpha_zero...")
    test_alpha_zero()
    print("Running test_scaling_zero...")
    test_scaling_zero()
    print("Running test_non_zero_adapter_effect...")
    test_non_zero_adapter_effect()
    print("Running test_state_cleanup_no_leakage...")
    test_state_cleanup_no_leakage()
    print("Running test_batch_independence...")
    test_batch_independence()
    print("Running test_equivalence_to_merged_weights...")
    test_equivalence_to_merged_weights()
    print("Running test_gradient_flow_and_frozen_backbone...")
    test_gradient_flow_and_frozen_backbone()
    print("Running test_layer_selection_strategy...")
    test_layer_selection_strategy()
    print("All LoRA tests passed successfully!")
