import os
import json
import torch
import torch.nn as nn
from non_invasive_fusion.models.shared import Shared
from lab_results.encoder import LabResultsEncoder
from non_invasive_fusion.models.lablora import HyperModulator
from lab_results.constants import LabResultsTokensToReturn, MASK_LAB_TEST_INDEX
from ecg.constants import ECGTokens
from non_invasive_fusion.constants import MergeAdapters

class HyperFuserContinual(Shared):
    def __init__(self, cfg, num_tasks, test_paths):
        super().__init__(cfg, num_tasks, create_lab_results_encoder=False)
        
        mapping_path = os.path.join(os.path.dirname(__file__), '..', '..', 'lab_results', 'lab_test_mapping.json')
        with open(mapping_path, 'r') as f:
            self.lab_test_mapping = json.load(f)
        self.lab_results_encoders = nn.ModuleDict()
        self.lab_results_projectors = nn.ModuleDict()
        self.lab_results_hypernets = nn.ModuleDict()
        
        head_loaded = False
        for test_name, path in test_paths.items():
            self.lab_results_encoders[test_name] = LabResultsEncoder(cfg.lab_results_encoder)
            self.lab_results_projectors[test_name] = nn.Linear(self.lab_results_encoders[test_name].out_dim, cfg.embed_dim)
            self.lab_results_hypernets[test_name] = HyperModulator(
                in_dim=self.cfg.embed_dim,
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
                init_betas_as_ones=cfg.adapters.get('init_betas_as_ones', False)
            )
            
            if path is not None:
                print(f"Loading weights for {test_name} from {path}")
                try:
                    state_dict = torch.load(path, map_location='cpu')
                    if 'model_state_dict' in state_dict:
                        state_dict = state_dict['model_state_dict']
                    elif 'state_dict' in state_dict:
                        state_dict = state_dict['state_dict']
                    
                    def load_submodule(submodule, prefix):
                        sub_sd = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
                        if not sub_sd:
                            prefix_pl = 'model.' + prefix
                            sub_sd = {k[len(prefix_pl):]: v for k, v in state_dict.items() if k.startswith(prefix_pl)}
                        if sub_sd:
                            submodule.load_state_dict(sub_sd, strict=True)
                            print(f"  -> Successfully loaded {len(sub_sd)} keys for '{prefix}'")
                        else:
                            print(f"  -> Warning: No weights found for '{prefix}' in {path}")
                    
                    load_submodule(self.lab_results_encoders[test_name], 'lab_results_encoder.')
                    load_submodule(self.lab_results_projectors[test_name], 'lab_results_projector.')
                    load_submodule(self.lab_results_hypernets[test_name], 'lab_results_hypernet.')
                    
                    if not head_loaded:
                        print(f"  -> Selected '{test_name}' as the primary source for classifier and ecg_projector weights.")
                        load_submodule(self.classifiers, 'classifiers.')
                        load_submodule(self.ecg_projector, 'ecg_projector.')
                        head_loaded = True

                except Exception as e:
                    print(f"Error loading weights from {path}: {e}")

    def forward(self, x):
        test_idxs = x['lab_results']['test_idxs']
        values = x['lab_results']['values']
        bs = test_idxs.shape[0]
        
        A_list = []
        B_list = []
        mask_list = []
        
        for test_name, encoder in self.lab_results_encoders.items():
            target_idx = self.lab_test_mapping[test_name]
            
            # Find occurrences of the target test
            mask = (test_idxs == target_idx)
            
            # Create masked singular inputs
            new_test_idxs = torch.full((bs, 1), MASK_LAB_TEST_INDEX, dtype=test_idxs.dtype, device=test_idxs.device)
            new_values = torch.zeros((bs, 1), dtype=values.dtype, device=values.device)
            
            row_indices, col_indices = torch.where(mask)
            new_test_idxs[row_indices, 0] = target_idx
            new_values[row_indices, 0] = values[row_indices, col_indices]
            
            single_lab_results = {'test_idxs': new_test_idxs, 'values': new_values}
            
            lab_results_encoded = encoder(
                single_lab_results, LabResultsTokensToReturn.ALL_STATES
            )
            lab_results_encoded = self.lab_results_projectors[test_name](lab_results_encoded)
            lab_results_mask = (new_test_idxs == MASK_LAB_TEST_INDEX).to(lab_results_encoded.device)
            
            A, B = self.lab_results_hypernets[test_name](lab_results_encoded, mask=lab_results_mask)
            
            A_list.append(A)
            B_list.append(B)
            mask_list.append(lab_results_mask.squeeze(1))
            
        A_stacked = torch.stack(A_list, dim=1)
        B_stacked = torch.stack(B_list, dim=1)
        mask_stacked = torch.stack(mask_list, dim=1)
        
        valid_count = (~mask_stacked).sum(dim=1).view(bs, 1, 1, 1, 1)
        valid_count = torch.clamp(valid_count, min=1.0)
        
        if self.cfg.adapters.merge_adapters == MergeAdapters.CLS_MEAN:
            cls_list = []
            for i in range(A_stacked.size(1)):
                cls_i = self.ecg_encoder.forward_with_adapters(
                    x["ecg"],
                    A=A_stacked[:, i],
                    B=B_stacked[:, i],
                    scalling=self.cfg.adapters.scalling,
                    tokens_to_use=ECGTokens.CLS
                ).squeeze(1)
                
                mask_i = mask_stacked[:, i].unsqueeze(1)
                cls_i = cls_i.masked_fill(mask_i, 0.0)
                cls_list.append(cls_i)
                
            cls_stacked = torch.stack(cls_list, dim=1)
            valid_count_cls = (~mask_stacked).sum(dim=1, keepdim=True)
            valid_count_cls = torch.clamp(valid_count_cls, min=1.0)
            
            cls = cls_stacked.sum(dim=1) / valid_count_cls
            
            A_final = A_stacked.sum(dim=1) / valid_count
            B_final = B_stacked.sum(dim=1) / valid_count
        else:
            if self.cfg.adapters.merge_adapters == MergeAdapters.MEAN:
                A_final = A_stacked.sum(dim=1) / valid_count
                B_final = B_stacked.sum(dim=1) / valid_count
            elif self.cfg.adapters.merge_adapters == MergeAdapters.RANK_STACK:
                B_final = B_stacked.moveaxis(1, -1).flatten(-2, -1)
                A_final = A_stacked.moveaxis(1, -2).flatten(-3, -2)
                B_final = B_final / valid_count
            else:
                raise ValueError(f'{self.cfg.adapters.merge_adapters} not suppoted!')
            
            cls = self.ecg_encoder.forward_with_adapters(
                x["ecg"],
                A=A_final,
                B=B_final,
                scalling=self.cfg.adapters.scalling,
                tokens_to_use=ECGTokens.CLS
            ).squeeze(1)
        
        cls_proj = self.ecg_projector(cls)
        logits = self.forward_classifiers(cls_proj)
            
        return {"logits": logits, "targets": x["targets"], "A": A_final, "B": B_final}

if __name__ == '__main__':
    from non_invasive_fusion.config_dataclass import load_config
    import os
    from ecg.constants import ECGEncoderType, HUBERT_MODELS
    from non_invasive_fusion.constants import HyperNetLayerSelectionStrategy
    
    # Load configuration from ../config.yaml
    cfg_path = os.path.join(os.path.dirname(__file__), '..', 'config.yaml')
    cfg = load_config(cfg_path)
    
    # Force OTIS V2 Base config
    cfg.ecg_encoder.encoder_type = ECGEncoderType.OTIS_V2
    cfg.ecg_encoder.size = "base" 
    cfg.embed_dim = 192 # Embed dim for OTIS V2 base
    cfg.adapters.head_in_size = 192 # Set dummy head_in_size since it's dynamically set
    cfg.adapters.layer_selection_strategy = HyperNetLayerSelectionStrategy.ALL
    
    # Simulate required input
    bs = 10
    cfg.device = 'cpu'
    # Dummy ECG input for OTIS V2: (bs, 1, 12, 1000) based on typical time-series input
    dummy_ecg = torch.randn(bs, 1, 12, 1000)
    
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
    
    # Using specific test names corresponding to the indices 18, 28, 40, 45
    # 18: Creatinine, 28: Lactate, 40: Potassium, 45: Troponin
    test_paths = {
        'Creatinine': None,
        'Lactate': None,
        'Potassium': None,
        'Troponin': None
    }

    # Initialize and test model
    model = HyperFuserContinual(cfg, num_tasks=1, test_paths=test_paths)
    
    # Test forward pass
    output = model(x)
    
    print(f'Logits shape: {output["logits"].shape}')
    print(f'Targets shape: {output["targets"].shape}')
    print('Summed A shape:', output['A'].shape)
    print('Summed B shape:', output['B'].shape)
