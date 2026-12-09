import torch
import torch.nn as nn
from non_invasive_fusion.models.shared import Shared
from lab_results.encoder import LabResultsEncoder
from non_invasive_fusion.constants import HyperNetModelSize, HyperNetLayerSelectionStrategy
from non_invasive_fusion.models.hypernet import HyperModulator
from lab_results.constants import LabResultsTokensToReturn
from ecg.constants import ECGTokens
from lab_results.constants import MASK_LAB_TEST_INDEX

class LabLoRA(Shared):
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