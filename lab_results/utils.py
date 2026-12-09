import torch
import json
import os

def compute_troponin_range():
    pass


def mean_pooling(token_embeddings, attention_mask):
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

_SYMILE_REVERSE_MAPPING = None

def get_reverse_mapping():
    global _SYMILE_REVERSE_MAPPING
    if _SYMILE_REVERSE_MAPPING is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        mapping_path = os.path.join(script_dir, "symile_lab_test_mapping.json")
        with open(mapping_path, 'r') as f:
            mapping = json.load(f)
        _SYMILE_REVERSE_MAPPING = {v: k for k, v in mapping.items()}
    return _SYMILE_REVERSE_MAPPING

def format_labs_to_strings(lab_results):
    reverse_mapping = get_reverse_mapping()
    test_idxs = lab_results['test_idxs']
    values = lab_results['values']
    
    if isinstance(test_idxs, torch.Tensor):
        test_idxs = test_idxs.tolist()
    if isinstance(values, torch.Tensor):
        values = values.tolist()
        
    batch_strings = []
    for b_idx in range(len(test_idxs)):
            sample_strs = []
            for i in range(len(test_idxs[b_idx])):
                idx = test_idxs[b_idx][i]
                if idx != -1:
                    name = reverse_mapping.get(idx, "Unknown")
                    val = round(values[b_idx][i], 3)
                    sample_strs.append(f"{name}: {val}")
            batch_strings.append('\n'.join(sample_strs))
    print(len(batch_strings))
    return batch_strings
