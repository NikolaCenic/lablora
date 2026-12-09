import torch
import torch.nn as nn
import json
import os
from lab_results.constants import MASK_LAB_TEST_INDEX

class FusionTransformerContinual(nn.Module):
    def __init__(self, models_dict):
        super().__init__()
        self.models = nn.ModuleDict(models_dict)
        
        mapping_path = os.path.join(os.path.dirname(__file__), '..', '..', 'lab_results', 'lab_test_mapping.json')
        with open(mapping_path, 'r') as f:
            self.lab_test_mapping = json.load(f)
            
        # The classifiers are the same for all models now, so we can just use one of them.
        self.classifiers = list(self.models.values())[0].classifiers
        
    def forward(self, x):
        all_cls = []
        test_idxs = x['lab_results']['test_idxs']
        values = x['lab_results']['values']
        bs = test_idxs.shape[0]
        
        for test_name, model in self.models.items():
            target_idx = self.lab_test_mapping[test_name]
            
            mask = (test_idxs == target_idx)
            
            new_test_idxs = torch.full((bs, 1), MASK_LAB_TEST_INDEX, dtype=test_idxs.dtype, device=test_idxs.device)
            new_values = torch.zeros((bs, 1), dtype=values.dtype, device=values.device)
            
            row_indices, col_indices = torch.where(mask)
            new_test_idxs[row_indices, 0] = target_idx
            new_values[row_indices, 0] = values[row_indices, col_indices]
            
            single_lab_results = {'test_idxs': new_test_idxs, 'values': new_values}
            
            masked_x = {
                'ecg': x['ecg'],
                'targets': x['targets'],
                'lab_results': single_lab_results
            }
            
            cls, _, _ = model.forward_features(masked_x)
            all_cls.append(cls)
            
        # Average the CLS tokens from all models
        avg_cls = torch.stack(all_cls, dim=0).mean(dim=0)
        
        # Pass the averaged CLS representation through the single classification head
        logits = torch.cat([classifier(avg_cls) for classifier in self.classifiers], axis=1)
        
        return {"logits": logits, "targets": x["targets"]}
