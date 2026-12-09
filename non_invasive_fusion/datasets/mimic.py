from non_invasive_fusion.datasets.shared import SharedDataset
from typing import Optional
import pandas as pd
import torch
import math
from ecg.utils import ECGTransform,ECGTransformHubert
from ecg.constants import ECGEncoderType

from non_invasive_fusion.constants import (
    TrainSetting,
    MIMIC_SPLITS,
    RELEVANT_LAB_TEST,
    LabResultsSelection,
    MIMICPaths,
)
import random
import os
from tqdm import tqdm


class MIMICNonInvasiveDataset(SharedDataset):

    def __init__(self,  ecg_encoder_type:ECGEncoderType, task:str, setting:TrainSetting, lab_results_selection:LabResultsSelection | list[str],use_lab_tests:bool,require_all_tests:bool=False, ecg_seconds:int=10,num_of_samples :int | str | None=None, relevant_lab_results=None):
        self.setting = setting
        self.num_of_samples = num_of_samples
        self.task = task
        ecg_f = 500
        self.ecg_span = ecg_seconds*ecg_f
        
        self.lab_results_selection= lab_results_selection
        self.use_lab_tests = use_lab_tests
        self.require_all_tests = require_all_tests 
        self.ecg_transform = ECGTransformHubert() if ecg_encoder_type == ECGEncoderType.HUBERT else ECGTransform()
        if self.setting == TrainSetting.TRAIN:
            self.relevant_lab_results = relevant_lab_results or RELEVANT_LAB_TEST
        else:
            self.relevant_lab_results = RELEVANT_LAB_TEST
        
        self.load_samples()
        

    def load_samples(self):
        data = pd.read_csv(MIMIC_SPLITS[self.setting])
        if self.require_all_tests:
            num_samples_prior_to_dropping = len(data)
            data.dropna(subset=RELEVANT_LAB_TEST.keys(), inplace=True)
            print(f'Samples with required tests: {len(data)}/{num_samples_prior_to_dropping}')

        self.samples = []

        if isinstance(self.num_of_samples, int) and self.num_of_samples > 0:
            data = data.iloc[:self.num_of_samples]
        elif isinstance(self.num_of_samples, str) and self.num_of_samples.endswith('%'):
            percentage = float(self.num_of_samples[:-1]) / 100.0
            data = data.iloc[:int(len(data) * percentage)]
        for _, row in data.iterrows():

            lab_results = [{'name':lab_test, 'value': float(row[lab_test]), 'unit': 'unknown'} for lab_test in RELEVANT_LAB_TEST.keys() if not math.isnan(row[lab_test])]            
            if lab_results == []:
                continue
            lab_results = list(sorted(lab_results, key=lambda x:x['name']))
                        
            self.samples.append({
                'target': torch.tensor([row[self.task]]).float(),
                'ecg': os.path.join(MIMICPaths.READY_ECGS, row['path']),
                'lab_results': lab_results
            })
        print(f'{self.setting} samples: {len(self.samples)} patients: {len(data["subject_id"].unique())}')   
        
        self.get_dataset_balance(verbose=True)

        
    def load_ecg(self, ecg_path):
        ecg = torch.load(ecg_path).float().T.unsqueeze(0)  # 12, N

        ecg_length = ecg.shape[-1]
        if self.setting == TrainSetting.TRAIN and ecg_length > self.ecg_span:
            first = random.randint(0, ecg_length - self.ecg_span - 1)
        else:
            first = 0
        ecg =ecg[:, :, first : first + self.ecg_span]
        return self.ecg_transform(ecg)
    
    def get_dataset_balance(self, verbose = False):
        zeros = len([s for s in self.samples if s["target"].item() == 0])
        ones = len([s for s in self.samples if s["target"].item() == 1])
        if verbose:
            print(f'{self.setting.capitalize()} Set Dataset Balance:')
            print(f'{self.task} 0s: {zeros} 1s: {ones}')
        return [(self.task, {'0':zeros, '1':ones})]
   
               
if __name__ == '__main__':
    dataset = MIMICNonInvasiveDataset(ecg_encoder_type=ECGEncoderType.OTIS_V2, setting=TrainSetting.VAL, lab_results_selection=LabResultsSelection.ALL)
    
    s = dataset[0]
    print(s.keys())
    print(s['ecg'].shape, s['targets'], s['lab_results'])
