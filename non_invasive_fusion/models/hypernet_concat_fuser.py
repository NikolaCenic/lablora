import torch
import torch.nn as nn
from ecg.constants import ECGTokens
from non_invasive_fusion.models.shared import Shared
from non_invasive_fusion.constants import HyperNetModelSize, RELEVANT_LAB_TEST
from non_invasive_fusion.models.lablora import HyperModulator
from lab_results.constants import LabResultsTokensToReturn, MASK_LAB_TEST_INDEX

class HypernetConcatFuser(Shared):
    def __init__(self, cfg, num_tasks=1):
        super().__init__(cfg, num_tasks)
        
        layer_strategy = cfg.adapters.layer_selection_strategy
        if layer_strategy == HyperNetLayerSelectionStrategy.ALL:
            num_of_encoder_layers = self.ecg_encoder.num_of_states
        elif layer_strategy == HyperNetLayerSelectionStrategy.LAST:
            num_of_encoder_layers = 1
        elif isinstance(layer_strategy, (list, tuple)) or type(layer_strategy).__name__ == 'ListConfig':
            num_of_encoder_layers = len(layer_strategy)
        else:
            raise ValueError(f"Unknown layer_selection_strategy: {layer_strategy}")
            
        self.lab_results_hypernet = HyperModulator(in_dim=self.cfg.embed_dim,
                                                            out_dim=self.ecg_encoder.out_dim,
                                                            rank=cfg.adapters.rank,
                                                            model_size=cfg.adapters.hypernet_model_size,
                                                             num_of_adapters=cfg.adapters.num_of_adapters,
                                                             layer_emb_dim=cfg.adapters.layer_emb_dim,
                                                             module_emb_dim=cfg.adapters.module_emb_dim,
                                                            num_of_encoder_layers=num_of_encoder_layers,
                                                           
                                                            head_in_size=cfg.adapters.head_in_size,
                                                            head_use_bias=cfg.adapters.head_use_bias,
                                                            dropout=cfg.adapters.get('dropout', 0.05),
                                                            zero_init_head=cfg.adapters.get('zero_init_head', False),
                                                            max_norm=cfg.adapters.get('max_norm', None),
                                                            norm_type=cfg.adapters.get('norm_type', 'max_norm'),
                                                            init_betas_as_ones=cfg.adapters.get('init_betas_as_ones', False)
                                                            )
        
        # Concat Fuser components

        self.cls_token = nn.Parameter(
            nn.init.normal_(torch.empty(1, cfg.embed_dim), std=0.02)
        )
        

        self.lab_results_pad_token = nn.Parameter(
            nn.init.normal_(torch.empty(len(cfg.data.relevant_lab_results), cfg.embed_dim), std=0.02)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.embed_dim,
            nhead=cfg.fusion_encoder.attention_heads,
            batch_first=True,
            norm_first=True,
        )

        self.fusion_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.fusion_encoder.transformer_layers
        )

    def forward(self, x):
        bs = x['targets'].shape[0]
        
        # 1. CLS Token setup
        cls_token = self.cls_token.unsqueeze(0).repeat(bs, 1, 1)
        all_tokens = [cls_token]
        # True value in mask means this token is padded
        mask = [
            torch.zeros(
                bs,
                1,
                dtype=torch.bool,
                device=self.cls_token.device,
            )
        ]
        
        # 2. Lab Results -> Hypernet -> ECG Adapters
        lab_results_encoded_all = self.lab_results_encoder(
            x["lab_results"], LabResultsTokensToReturn.ALL_STATES
        )
        lab_results_encoded_all = self.lab_results_projector(lab_results_encoded_all)
        lab_results_mask = (x['lab_results']['test_idxs'] == MASK_LAB_TEST_INDEX).to(lab_results_encoded_all.device)
        A, B = self.lab_results_hypernet(lab_results_encoded_all, mask=lab_results_mask)
        
        # 3. ECG Encoding with injected adapters
        ecg_tokens = self.ecg_encoder.forward_with_adapters(
            x["ecg"],
            A=A,
            B=B,
            scalling=self.cfg.adapters.scalling,
            tokens_to_use=ECGTokens.PATCH
        )
        ecg_tokens = self.ecg_projector(ecg_tokens)
        all_tokens.append(ecg_tokens)
        mask.append(
            torch.zeros(bs, ecg_tokens.shape[1], dtype=torch.bool, device=self.cls_token.device)
        )
        
            
        all_tokens.append(lab_results_encoded_all)
        mask.append(lab_results_mask)

        cls = self.fusion_encoder(
                    src= torch.cat(all_tokens, dim=1),
                    src_key_padding_mask=torch.cat(mask, dim=1),
                )[:, 0]
        
        logits = self.forward_classifiers(cls)
        return {'logits': logits, 'targets': x['targets'], 'A': A, 'B': B}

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
    
    # Targets matching lab results batch size
    dummy_targets = torch.randint(0, 2, (bs, 1)).float()
    
    x = {
        'ecg': dummy_ecg,
        'lab_results': lab_results,
        'targets': dummy_targets
    }
    
    # Initialize and test model
    model = HypernetConcatFuser(cfg, num_tasks=1)
    output = model(x)
    
    print(f"Logits shape: {output['logits'].shape}")
    print(f"Targets shape: {output['targets'].shape}")
