import torch
import torch.nn as nn
from ecg.constants import ECGTokens
from non_invasive_fusion.models.shared import Shared
from non_invasive_fusion.constants import  RELEVANT_LAB_TEST
from lab_results.constants import LabResultsTokensToReturn, MASK_LAB_TEST_INDEX

class ConcatFuser(Shared):
    def __init__(self, cfg, num_tasks):
        super().__init__(cfg, num_tasks)
    
        self.cls_token = nn.Parameter(
            nn.init.normal_(torch.empty(1, cfg.embed_dim), std=0.02)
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
        

        ecg_tokens = self.ecg_encoder(x['ecg'], tokens_to_use=ECGTokens.PATCH)
        ecg_tokens = self.ecg_projector(ecg_tokens)
        all_tokens.append(ecg_tokens)
        mask.append(
                torch.zeros(bs, ecg_tokens.shape[1], dtype=torch.bool, device=self.cls_token.device)
            )
        
        lab_results_tokens = self.lab_results_encoder(
                x['lab_results'], LabResultsTokensToReturn.LAST_STATE
            )
        lab_results_tokens = self.lab_results_projector(lab_results_tokens)
        all_tokens.append(lab_results_tokens)

        lab_results_mask = (x['lab_results']['test_idxs'] == MASK_LAB_TEST_INDEX).to(self.cls_token.device)
        mask.append(lab_results_mask)
        fused = self.fusion_encoder(
            src= torch.cat(all_tokens, dim=1),
            #src_key_padding_mask=torch.cat(mask, dim=1),
        )
        cls = fused[:, 0]

        logits = self.forward_classifiers(cls)
        return {'logits': logits, 'targets': x['targets']}

if __name__ == '__main__':
    from omegaconf import OmegaConf
    import os

    # Load configuration from ../config.yaml
    cfg_path = os.path.join(os.path.dirname(__file__), '..', 'config.yaml')
    cfg = OmegaConf.load(cfg_path)
    
    # Fix uppercase values in config to match Enums (which are lowercase)
    cfg.ecg_encoder.encoder_type = cfg.ecg_encoder.encoder_type.lower()
    cfg.ecg_encoder.checkpoint = cfg.ecg_encoder.checkpoint.lower()
    cfg.lab_results_encoder.encoder_type = cfg.lab_results_encoder.encoder_type.lower()
    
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
    
    lab_results = {
            'test_idxs': torch.tensor([[45]]*10),
            'values':torch.rand(10,1)
        }
     
    # Targets matching lab results batch size
    dummy_targets = torch.randint(0, 2, (bs, 1)).float()
    
    x = {
        'ecg': dummy_ecg,
        'lab_results': lab_results,
        'targets': dummy_targets
    }
    
    # Initialize and test model
    model = ConcatFuser(cfg)
    output = model(x)
    
    print(f'Logits shape: {output["logits"].shape}')
    print(f'Targets shape: {output["targets"].shape}')