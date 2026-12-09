import torch
import torch.nn as nn
import math
from ecg.constants import ECGTokens
from non_invasive_fusion.models.shared import Shared
from non_invasive_fusion.models.lablora import kaiming_uniform_manual_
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


if __name__ == '__main__':
    from non_invasive_fusion.config_dataclass import load_config
    import os

    # Load configuration from ../config.yaml
    cfg_path = os.path.join(os.path.dirname(__file__), '..', 'config.yaml')
    cfg = load_config(cfg_path)
    
    # Simulate required input
    bs = 10
    # ECG dummy input: (bs, 1, 12, 500 * seconds)
    dummy_ecg = torch.randn(bs, 1, 12, 500 * cfg.ecg_encoder.seconds)
    
    lab_results = {
        'test_idxs': torch.tensor([
            [18, 40, 45, 51], [18, 40, 45, 51], [18, 28, 40, 45], [18, 40, 45, 51], [18, 28, 40, 45],
            [18, 40, 45, 51], [18, 28, 40, 45], [18, 28, 40, 45], [18, 28, 40, 45], [18, 28, 40, 45]
        ]),
        'values': torch.tensor([
            [5.9000, 4.1000, 0.0700, 0.0000], [1.8000, 4.1000, 0.0000, 0.0000], [0.9000, 8.1000, 3.1000, 0.0000],
            [1.0000, 3.8000, 0.5000, 0.0000], [2.8000, 4.4000, 7.0000, 0.2600], [3.0000, 3.9000, 0.0500, 0.0000],
            [1.6000, 0.7000, 5.6000, 0.5300], [3.0000, 1.3000, 4.3000, 0.2400], [0.8000, 1.0000, 4.8000, 0.6000],
            [1.0000, 1.9000, 4.4000, 0.0000]
        ])
    }
    
    #lab_results = {
    #        'test_idxs': torch.tensor([[45]]*10),
    #        'values':torch.rand(10,1)
    #    }
     
    # Targets matching lab results batch size
    dummy_targets = torch.randint(0, 2, (bs, 1)).float()
    
    x = {
        'ecg': dummy_ecg,
        'lab_results': lab_results,
        'targets': dummy_targets
    }
    
    # Initialize and test model
    model = ECGWithLora(cfg, num_tasks=1)
    output = model(x)
    
    print(f'Logits shape: {output["logits"].shape}')
    print(f'Targets shape: {output["targets"].shape}')