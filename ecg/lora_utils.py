from contextlib import contextmanager
import re
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from non_invasive_fusion.constants import HyperNetLayerSelectionStrategy

PROJS: Tuple[str, str, str] = ("q_proj", "k_proj", "v_proj")
_PAT = re.compile(r"layers\.(\d+)\..*?(q_proj|k_proj|v_proj)$")

LayerSelection = Union[Sequence[int], HyperNetLayerSelectionStrategy, None]


def _resolve_layers(all_layers: List[int], layers: LayerSelection) -> List[int]:
    """Resolve a layer selection strategy or explicit index list against available layer indices."""
    if layers is None or layers == HyperNetLayerSelectionStrategy.ALL:
        return list(all_layers)
    if layers == HyperNetLayerSelectionStrategy.LAST:
        return all_layers[-1:]
    max_layer = max(all_layers)
    return [int(l) for l in layers if int(l) <= max_layer]


def _check_ab(
    A: torch.Tensor,
    B: torch.Tensor,
    bs: int,
    num_layers: int,
    d_in: int,
    d_out: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if A.dim() != 5 or B.dim() != 5:
        raise ValueError("A must be (bs, L, 3, r, d_in), B must be (bs, L, 3, d_out, r)")
    if A.shape[1:3] != (num_layers, 3) or B.shape[1:3] != (num_layers, 3):
        raise ValueError(f"Expected L={num_layers}, 3 projections; got A{tuple(A.shape)} B{tuple(B.shape)}")
    if A.shape[-1] != d_in or B.shape[-2] != d_out or A.shape[-2] != B.shape[-1]:
        raise ValueError(f"Shape mismatch: d_in={d_in}, d_out={d_out}, A{tuple(A.shape)} B{tuple(B.shape)}")
    if A.shape[0] not in (1, bs) or B.shape[0] not in (1, bs):
        raise ValueError(f"Batch dim must be 1 or {bs}; got A={A.shape[0]}, B={B.shape[0]}")
    return A.expand(bs, *A.shape[1:]), B.expand(bs, *B.shape[1:])


# ======================================================================
# OTIS LoRA (fused block.attn.qkv Linear(D, 3*D))
# ======================================================================


class QKVLoRALinear(nn.Module):
    """Frozen fused QKV Linear(D, 3*D) + slot for per-sample (A, B) of shape (bs, 3, r, D) and (bs, 3, D, r)."""

    def __init__(self, base_qkv: nn.Linear):
        super().__init__()
        self.in_features = base_qkv.in_features
        self.out_features = base_qkv.out_features
        self.weight = base_qkv.weight
        self.bias = base_qkv.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.A: Optional[torch.Tensor] = None  # (bs, 3, r, d_in)
        self.B: Optional[torch.Tensor] = None  # (bs, 3, d_out, r)
        self.scaling: float = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (bs, N, D)
        y = torch.nn.functional.linear(x, self.weight, self.bias)
        if self.A is None or self.B is None:
            return y
        h = torch.einsum("bti,bmri->btmr", x, self.A)
        lora_out = torch.einsum("btmr,bmor->btmo", h, self.B).flatten(-2, -1)
        return y + self.scaling * lora_out


class OtisLoRAInjector(nn.Module):
    """Patches `block.attn.qkv` on selected OTIS blocks with `QKVLoRALinear`."""

    def __init__(
        self,
        encoder: nn.Module,
        layers: LayerSelection = HyperNetLayerSelectionStrategy.ALL,
        scaling: float = 1.0,
        freeze: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.scaling = scaling
        if freeze:
            for p in encoder.parameters():
                p.requires_grad = False

        all_layers = list(range(len(encoder.blocks)))
        self.layers = _resolve_layers(all_layers, layers)

        self.slots: List[QKVLoRALinear] = []
        for l in self.layers:
            block = encoder.blocks[l]
            slot = QKVLoRALinear(block.attn.qkv)
            block.attn.qkv = slot
            self.slots.append(slot)

        base = self.slots[0]
        self.d_in, self.d_out = base.in_features, base.out_features // 3

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.encoder, name)

    @contextmanager
    def adapters(self, A: Optional[torch.Tensor], B: Optional[torch.Tensor], bs: int):
        if A is not None and B is not None:
            A, B = _check_ab(A, B, bs, len(self.layers), self.d_in, self.d_out)
        try:
            if A is not None and B is not None:
                for i, slot in enumerate(self.slots):
                    slot.A, slot.B, slot.scaling = A[:, i], B[:, i], self.scaling
            yield
        finally:
            for slot in self.slots:
                slot.A = slot.B = None

    def forward(self, ecg: torch.Tensor, A: Optional[torch.Tensor] = None, B: Optional[torch.Tensor] = None, **kwargs):
        if A is None or B is None:
            return self.encoder(ecg, **kwargs)
        with self.adapters(A, B, ecg.shape[0]):
            return self.encoder(ecg, **kwargs)


# ======================================================================
# HuBERT LoRA (separate q_proj, k_proj, v_proj Linear(D, D))
# ======================================================================


class _LoRASlot(nn.Module):
    """Frozen Linear(d_in, d_out) + slot for a per-sample (A, B) pair."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.A: Optional[torch.Tensor] = None  # (bs, r, d_in)
        self.B: Optional[torch.Tensor] = None  # (bs, d_out, r)
        self.scaling: float = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (bs, T, d_in)
        y = torch.nn.functional.linear(x, self.weight, self.bias)
        if self.A is None or self.B is None:
            return y
        h = torch.einsum("bti,bri->btr", x, self.A)
        return y + self.scaling * torch.einsum("btr,bor->bto", h, self.B)


class HubertLoRAInjector(nn.Module):
    """Patches `q_proj`, `k_proj`, `v_proj` on selected HuBERT layers with `_LoRASlot`."""

    def __init__(
        self,
        encoder: nn.Module,
        layers: LayerSelection = HyperNetLayerSelectionStrategy.ALL,
        scaling: float = 1.0,
        freeze: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.scaling = scaling
        if freeze:
            for p in encoder.parameters():
                p.requires_grad = False

        found = {}
        for name, mod in list(encoder.named_modules()):
            m = _PAT.search(name)
            if m and isinstance(mod, nn.Linear):
                found[(int(m.group(1)), m.group(2))] = name
        if not found:
            raise ValueError("No q/k/v projections found; check named_modules().")

        all_layers = sorted({l for l, _ in found})
        self.layers = _resolve_layers(all_layers, layers)

        # slots[i][j] -> slot for layer self.layers[i], projection PROJS[j]
        self.slots: List[List[_LoRASlot]] = []
        for l in self.layers:
            row = []
            for p in PROJS:
                name = found[(l, p)]
                parent_name, child = name.rsplit(".", 1)
                parent = encoder.get_submodule(parent_name)
                slot = _LoRASlot(getattr(parent, child))
                setattr(parent, child, slot)
                row.append(slot)
            self.slots.append(row)

        base = self.slots[0][0]
        self.d_in, self.d_out = base.in_features, base.out_features

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.encoder, name)

    @contextmanager
    def adapters(self, A: Optional[torch.Tensor], B: Optional[torch.Tensor], bs: int):
        if A is not None and B is not None:
            A, B = _check_ab(A, B, bs, len(self.layers), self.d_in, self.d_out)
        try:
            if A is not None and B is not None:
                for i, row in enumerate(self.slots):
                    for j, slot in enumerate(row):
                        slot.A, slot.B, slot.scaling = A[:, i, j], B[:, i, j], self.scaling
            yield
        finally:
            for row in self.slots:
                for slot in row:
                    slot.A = slot.B = None

    def forward(self, ecg: torch.Tensor, A: Optional[torch.Tensor] = None, B: Optional[torch.Tensor] = None, **kwargs):
        if A is None or B is None:
            out = self.encoder(ecg, **kwargs)
        else:
            with self.adapters(A, B, ecg.shape[0]):
                out = self.encoder(ecg, **kwargs)
        return getattr(out, "last_hidden_state", out)
