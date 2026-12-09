import torch
import torch.nn as nn
import math
from ecg.constants import ECGTokens
from non_invasive_fusion.models.shared import Shared
from non_invasive_fusion.models.hypernet import kaiming_uniform_manual_
from non_invasive_fusion.constants import HyperNetLayerSelectionStrategy

class ECGWithLora(Shared):
    def __init__(self, cfg, num_tasks, num_of_adapters=3, create_lab_results_encoder=False):
        super().__init__(cfg, num_tasks, create_lab_results_encoder=create_lab_results_encoder)
        
        layer_strategy = cfg.adapters.layer_selection_strategy
        if layer_strategy == HyperNetLayerSelectionStrategy.ALL:
            self.num_of_layers = self.ecg_encoder.num_of_states
        elif layer_strategy == HyperNetLayerSelectionStrategy.LAST:
            self.num_of_layers = 1
        elif isinstance(layer_strategy, (list, tuple)) or type(layer_strategy).__name__ == 'ListConfig':
            self.num_of_layers = len(layer_strategy)
        else:
            raise ValueError(f"Unknown layer_selection_strategy: {layer_strategy}")

        self.num_of_adapters = num_of_adapters
        self.rank = cfg.adapters.rank

        out_dim = self.ecg_encoder.out_dim

        self.lora_A = nn.Parameter(
            torch.empty(self.num_of_layers, num_of_adapters, self.rank, out_dim)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.num_of_layers, num_of_adapters, out_dim, self.rank)
        )

        kaiming_uniform_manual_(self.lora_A, fan_in=out_dim)
        nn.init.zeros_(self.lora_B)
        

    def get_lora_weights(self, x):
        bs = x['ecg'].shape[0]
        # lora_A: (L, Ad, rank, out_dim) - initialized randomly (down-projection)
        # lora_B: (L, Ad, out_dim, rank) - initialized to 0 (up-projection)
        A = self.lora_A.unsqueeze(0).expand(bs, -1, -1, -1, -1)  # (BS, L, Ad, R, D)
        B = self.lora_B.unsqueeze(0).expand(bs, -1, -1, -1, -1)  # (BS, L, Ad, D, R)
        return B, A

    def forward(self, x):
        B, A = self.get_lora_weights(x)
        cls = self.ecg_encoder.forward_with_adapters(
                    x["ecg"],
                    tokens_to_use=ECGTokens.CLS,
                    A=A,
                    B=B,
                    scalling=self.cfg.adapters.scalling
                ).squeeze(1)
        cls = self.ecg_projector(cls)
        
        logits = self.forward_classifiers(cls)
                
        return {"logits": logits, "targets": x["targets"], "A": A, "B": B}