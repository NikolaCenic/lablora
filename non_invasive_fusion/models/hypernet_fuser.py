import torch
import torch.nn as nn
from non_invasive_fusion.models.shared import Shared
from lab_results.encoder import LabResultsEncoder
from non_invasive_fusion.constants import HyperNetModelSize, HyperNetLayerSelectionStrategy
from non_invasive_fusion.models.lablora import HyperModulator
from lab_results.constants import LabResultsTokensToReturn
from ecg.constants import ECGTokens
from lab_results.constants import MASK_LAB_TEST_INDEX

class HypernetFuser(Shared):
    def __init__(self, cfg, num_tasks):
        super().__init__(cfg, num_tasks)

        self.lab_results_hypernet = HyperModulator(in_dim=self.cfg.embed_dim,
                                                    out_dim=self.ecg_encoder.out_dim,
                                                    rank=cfg.adapters.rank,
                                                    model_size=cfg.adapters.hypernet_model_size,
                                                     num_of_adapters=cfg.adapters.num_of_adapters,
                                                     layer_emb_dim=cfg.adapters.layer_emb_dim,
                                                     module_emb_dim=cfg.adapters.module_emb_dim,
                                                    num_of_encoder_layers=self.ecg_encoder.num_of_states,
                                                   
                                                    head_in_size=cfg.adapters.head_in_size,
                                                    head_use_bias=cfg.adapters.head_use_bias,
                                                    merge_adapters=cfg.adapters.merge_adapters,
                                                    dropout=cfg.adapters.get('dropout', 0.05),
                                                    device=cfg.device,
                                                    zero_init_head=cfg.adapters.get('zero_init_head', False),
                                                    max_norm=cfg.adapters.get('max_norm', None),
                                                    norm_type=cfg.adapters.get('norm_type', 'max_norm'),
                                                    init_betas_as_ones=cfg.adapters.get('init_betas_as_ones', False))

        

    def forward(self, x):
        lab_results_encoded = self.lab_results_encoder(
                x["lab_results"], LabResultsTokensToReturn.ALL_STATES
            )
        lab_results_encoded = self.lab_results_projector(lab_results_encoded)
        lab_results_mask = (x['lab_results']['test_idxs'] == MASK_LAB_TEST_INDEX).to(lab_results_encoded.device)
        
        A, B = self.lab_results_hypernet(lab_results_encoded,mask=lab_results_mask)
        
        cls = self.ecg_encoder.forward_with_adapters(
            x["ecg"],
            A=A,
            B=B,
            scalling=self.cfg.adapters.scalling,
            tokens_to_use=ECGTokens.CLS
        ).squeeze(1)
        cls = self.ecg_projector(cls)
        logits = self.forward_classifiers(cls)
        return {"logits": logits, "targets": x["targets"], "A": A, "B": B}


if __name__ == '__main__':
    from non_invasive_fusion.config_dataclass import load_config
    import os
    from ecg.constants import ECGEncoderType, HUBERT_MODELS
    # Load configuration from ../config.yaml
    cfg_path = os.path.join(os.path.dirname(__file__), '..', 'config.yaml')
    cfg = load_config(cfg_path)
    
    # Force Hubert Small config
    cfg.ecg_encoder.encoder_type = ECGEncoderType.HUBERT
    cfg.ecg_encoder.size = "large" # Assuming 'base' is used for small/base hubert if not "small"
    cfg.embed_dim = HUBERT_MODELS[cfg.ecg_encoder.size]['embed_dim'] # Dummy embed dim for testing
    cfg.adapters.head_in_size = 512 # Set dummy head_in_size since it's dynamically set
    
    # Simulate required input
    bs = 10
    cfg.device = 'cpu'
    # Dummy ECG input for Hubert: (bs, 6000) based on typical time-series input
    dummy_ecg = torch.randn(bs, 6000)
    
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
    model = HypernetFuser(cfg, num_tasks=1)
    
    # Test forward pass
    output = model(x)
    
    print(f'Logits shape: {output["logits"].shape}')
    print(f'Targets shape: {output["targets"].shape}')