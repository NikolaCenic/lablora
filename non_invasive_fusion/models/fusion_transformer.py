import torch
import torch.nn as nn
import math
from ecg.constants import ECGTokens
from non_invasive_fusion.models.ecg_lora import ECGWithLora
from non_invasive_fusion.constants import RELEVANT_LAB_TEST
from lab_results.constants import LabResultsTokensToReturn, MASK_LAB_TEST_INDEX

class FusionTransformer(ECGWithLora):
    def __init__(self, cfg, num_tasks, num_of_adapters=3):
        super().__init__(cfg, num_tasks, num_of_adapters=num_of_adapters, create_lab_results_encoder=True)
        
        self.lab_results_projector = nn.Linear(self.lab_results_encoder.out_dim, cfg.embed_dim)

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

    def forward_features(self, x):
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
        
        B, A = self.get_lora_weights(x)
        
        ecg_tokens = self.ecg_encoder.forward_with_adapters(
            x['ecg'],
            tokens_to_use=ECGTokens.PATCH,
            A=A,
            B=B,
            scalling=self.cfg.adapters.scalling
        )
        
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
        
        cls = self.fusion_encoder(
            src= torch.cat(all_tokens, dim=1),
            src_key_padding_mask=torch.cat(mask, dim=1),
        )[:, 0]
        return cls, A, B

    def forward(self, x):
        cls, A, B = self.forward_features(x)
        logits = self.forward_classifiers(cls)
        return {'logits': logits, 'targets': x['targets'], 'A': A, 'B': B}
