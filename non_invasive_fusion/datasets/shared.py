import torch
from torch.utils.data import Dataset
import numpy as np
import copy
import random
from non_invasive_fusion.constants import TrainSetting, LabResultsSelection
from lab_results.constants import MASK_LAB_TEST_INDEX
from non_invasive_fusion.constants import RELEVANT_LAB_TEST
import os
import json

def load_lab_test_mapping():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mapping_path = os.path.join(os.path.dirname(os.path.dirname(script_dir)), "lab_results", "lab_test_mapping.json")
    with open(mapping_path, 'r') as f:
        return json.load(f)

LAB_TEST_MAPPING = load_lab_test_mapping()

class SharedDataset(Dataset):
    def __len__(self):
        if isinstance(self.num_of_samples, int) and self.num_of_samples > 0:
            return min(self.num_of_samples, len(self.samples))
        return len(self.samples) 

    def get_troponin_values(self):
        return np.array([
            next((t['value'] for t in s['lab_results'] if t['name'] == 'Troponin'), np.nan)
            for s in self.samples
        ])

    def pos_weights(self):
        return torch.tensor([b[1]['0'] / b[1]['1'] for b in self.get_dataset_balance()])
    def collate_fn(self, batch):
            ordered_test_names = sorted(RELEVANT_LAB_TEST.keys())
            
            batch_ecgs = []
            batch_targets = []
            batch_lab_names = []
            batch_lab_values = []
            
            for s in batch:
                batch_ecgs.append(s["ecg"])
                batch_targets.append(s["targets"])
                
                sample_labs = {t['name']: t['value'] for t in s['lab_results']}
                
                names = []
                values = []
                for test_name in ordered_test_names:
                    if test_name in sample_labs:
                        names.append(test_name)
                        values.append(sample_labs[test_name])
                    else:
                        names.append('Mask')
                        values.append(0.0)
                        
                batch_lab_names.append([LAB_TEST_MAPPING.get(n, MASK_LAB_TEST_INDEX) for n in names])
                batch_lab_values.append(values)
    
            return {
                "ecg": torch.stack(batch_ecgs),
                "lab_results": {
                    'test_idxs': torch.tensor(batch_lab_names, dtype=torch.long), 
                    'values': torch.tensor(batch_lab_values, dtype=torch.float32)
                },
                "targets": torch.stack(batch_targets),
            }
    def __getitem__(self, ind):
        sample = self.samples[ind]
        lab_results = copy.deepcopy(sample['lab_results'])

        if not self.use_lab_tests:
            lab_results = []
        elif self.lab_results_selection == LabResultsSelection.ONE:  
            if self.setting == TrainSetting.TRAIN:
                lab_results = [random.choice(lab_results)]
        elif self.lab_results_selection == LabResultsSelection.RANDOM_SELECTION:
            if self.setting == TrainSetting.TRAIN:
                num_to_pick = random.randint(1, len(lab_results))
                lab_results = random.sample(lab_results, k=num_to_pick)
        elif self.lab_results_selection == LabResultsSelection.ALL:
            pass

        elif not isinstance(self.lab_results_selection, str):
            lab_results = [t for t in lab_results if t['name'] in self.lab_results_selection]
        else: 
            lab_results = [t for t in lab_results if t['name'] == self.lab_results_selection]
            
        return {
            'ecg': self.load_ecg(sample['ecg']),
            'lab_results': lab_results,
            'targets': sample['target'].clone()
        }