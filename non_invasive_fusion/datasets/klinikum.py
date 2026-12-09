from non_invasive_fusion.datasets.shared import SharedDataset
from typing import Optional
import pandas as pd
import torch
import wfdb
from ecg.utils import ECGTransform
from non_invasive_fusion.constants import (
    TrainSetting,
    LabResultsSelection,
    RELEVANT_LAB_TEST,
    KLINIKUM_SPLITS,
    KlinikumFiles,
)
import random
import json
from ast import literal_eval
def load_lab_test_translation():
    with open(KlinikumFiles.LAB_TEST_TRANSLATION_TIMELINE_AND_OCC,'r') as f:
        return json.load(f)

class KlinikumNonInvasiveDataset(SharedDataset):
    def __init__(self, setting:TrainSetting,lab_results_selection:LabResultsSelection | list[str],severity:int|tuple, use_lab_tests:bool=True,   ecg_seconds:int=10,num_of_samples :Optional[int]=None, relevant_lab_results=None, fold:int=0, require_all_tests:bool=False, task:str='Stenosis'):
        self.setting = setting
        self.task = task
        self.severity = severity
        self.num_of_samples = num_of_samples
        ecg_f = 500
        self.lab_results_selection = lab_results_selection
        self.use_lab_tests = use_lab_tests
        self.ecg_span = ecg_seconds * ecg_f
        self.ecg_transform = ECGTransform()
        self.relevant_lab_results = relevant_lab_results or RELEVANT_LAB_TEST
        self.fold = fold
        self.require_all_tests = setting != TrainSetting.TRAIN or require_all_tests
        self.load_samples()
        
    def filter_lab_results(self, df):
        def check_whether_to_use_lab_test(x):
            for lab in RELEVANT_LAB_TEST.keys():
                if lab == x:
                    return True
            return False
        df = df[df['LABEL'].apply(check_whether_to_use_lab_test)]
        return df[df['VALUE'].notna()]
    
    def translate_label(self, label):
        label = label.replace('\xa0', '').replace('---', '').strip()
        if label not in self.lab_test_translation:
            return 'unknown'
        return  self.lab_test_translation[label]
    
    def load_samples(self):
        print(f'Creating {self.setting} Dataset...')
        data = pd.read_csv(KLINIKUM_SPLITS[self.setting](self.fold))[['angio_key', 'annotation']].drop_duplicates()
        
        # merge ecgs with annotations
        angio_ecg_match = pd.read_csv(KlinikumFiles.ANGIO_ECG_MATCH)[['angio_key','ecg_datetime', 'ecg_file']]
        data = data.merge(angio_ecg_match)
        
        # merge lab results with annotations and ecgs
        lab_results = pd.read_csv(KlinikumFiles.LAB_TESTS)
        lab_results['LABDatum'] = pd.to_datetime(lab_results['LABDatum'])
        lab_results['XA_Date'] = pd.to_datetime(lab_results['XA_Date'])
        lab_results = lab_results[lab_results['LABDatum'] < lab_results['XA_Date']]
        data = data.merge(lab_results, left_on = 'angio_key', right_on = 'XA_Study_name')

        self.lab_test_translation = load_lab_test_translation()
        data['LABEL'] = data['LABEL'].apply(self.translate_label)
        
        self.samples = []
        num_samples_prior_to_dropping = 0
        for (xa_key, ecg_file), group_data in data.groupby(['angio_key', 'ecg_file']):
            num_samples_prior_to_dropping += 1
            
            group_data['LABDatum'] = pd.to_datetime(group_data['LABDatum'])
            group_data['XA_Date'] = pd.to_datetime(group_data['XA_Date'])
            group_data['ecg_datetime'] = pd.to_datetime(group_data['ecg_datetime'])
            
            # keep only labs and ecgs prior to the XA
            group_data = group_data[group_data['LABDatum'] < group_data['XA_Date']]
            group_data = group_data[group_data['ecg_datetime'] < group_data['XA_Date']]
            
            # Assert that all kept lab tests and ECGs are strictly prior to angio
            assert (group_data['LABDatum'] < group_data['XA_Date']).all(), "Found lab test on or after XA_Date!"
            assert (group_data['ecg_datetime'] < group_data['XA_Date']).all(), "Found ECG on or after XA_Date!"
            
            # Keep lab result closest to ecg
            group_data['time_diff'] = (group_data['LABDatum'] - group_data['ecg_datetime']).abs()
            group_data = group_data.loc[group_data.groupby('LABEL')['time_diff'].idxmin()]
            if group_data.empty:
                continue
                        
            group_data = self.filter_lab_results(group_data)
            if group_data.empty:
                continue
            if self.require_all_tests:
                # in klinikum data we allow that Lactate is missing
                #relevant_lab_tests_klinikum = [t for t in self.relevant_lab_results]# if t != 'Lactate']
                relevant_lab_tests_klinikum = RELEVANT_LAB_TEST.keys()
                if not all(lab in group_data['LABEL'].values for lab in relevant_lab_tests_klinikum):
                    continue
            
            target = self.parse_annotations(literal_eval(group_data.iloc[0]['annotation']))
            if target is None:
                continue
            
            lab_results = [{'name': row['LABEL'], 'value': row['VALUE'], 'unit': row['unit']} for _, row in group_data.iterrows()]
            # Sort lab tests by name for consistency
            lab_results = sorted(lab_results, key=lambda x: x['name'])
            
            self.samples.append({'xa_key':xa_key,
                                 'target':torch.tensor([target]).float(),
                                'ecg':ecg_file,
                                'lab_results':lab_results})
            if isinstance(self.num_of_samples, int) and self.num_of_samples > 0:
                if len(self.samples) == self.num_of_samples:
                    break
                    
        if isinstance(self.num_of_samples, str) and self.num_of_samples.endswith('%'):
            percentage = float(self.num_of_samples[:-1]) / 100.0
            self.samples = self.samples[:int(len(self.samples) * percentage)]
                
        print(f'Samples with required tests: {len(self.samples)}/{num_samples_prior_to_dropping}')
        self.get_dataset_balance(verbose=True)
        
    def get_dataset_balance(self, verbose = False):
        zeros = len([s for s in self.samples if s["target"].item() == 0])
        ones = len([s for s in self.samples if s["target"].item() == 1])
        if verbose:
            print(f'{self.setting.capitalize()} Set Dataset Balance:')
            print(f'{self.task} 0s: {zeros} 1s: {ones}')
        return [(self.task, {'0':zeros, '1':ones})]
        
    def load_ecg(self, ecg_path):
        ecg = torch.from_numpy(wfdb.rdrecord(ecg_path).p_signal.T.copy()).unsqueeze(0).float()
        c, leads, ecg_length = ecg.shape # 1, 12 , N
        
        
        if ecg_length < self.ecg_span:
            ecg = torch.cat([ecg, torch.zeros(c, leads,  self.ecg_span - ecg_length)],dim = -1)
        
        if self.setting == TrainSetting.TRAIN and ecg_length > self.ecg_span:
            first = random.randint(0, ecg_length - self.ecg_span - 1)
        else:
            first = 0
        ecg =ecg[:, :, first : first + self.ecg_span]
        return self.ecg_transform(ecg)
    
    def parse_annotations(self,segment_annotations):
        stenosis = max([s['STENOSIS_DEGREE'] for s in segment_annotations])
        if isinstance(self.severity, int):
            return stenosis>=self.severity
        else:
            low, high =self.severity
            if stenosis <= low:
                return 0
            elif stenosis >= high:
                return 1
            else:
                return None
    
    @staticmethod
    def collate_fn_xboost(batch):
            return {
                "ecg": torch.stack([s["ecg"] for s in batch]),
                "lab_results": [s['lab_results'] for s in batch],
                "targets": torch.stack([s["targets"] for s in batch]),
            }
            
            
def plot_lab_test_counts_for_folds(fold=0):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    settings = [TrainSetting.TRAIN, TrainSetting.VAL, TrainSetting.TEST]
    
    for ax, setting in zip(axes, settings):
        dataset = KlinikumNonInvasiveDataset(
            setting=setting, 
            lab_results_selection=LabResultsSelection.ALL, 
            severity=(50,90), 
            require_all_tests=False, 
            fold=fold
        )
        
        lab_counts = {lab: 0 for lab in RELEVANT_LAB_TEST.keys()}
        
        for sample in dataset.samples:
            for lab_res in sample['lab_results']:
                name = lab_res['name']
                if name in lab_counts:
                    lab_counts[name] += 1
                    
        ax.bar(lab_counts.keys(), lab_counts.values())
        ax.set_title(f"{setting.value.capitalize()} Set (n={len(dataset)})")
        ax.set_ylabel("Number of Patients")
        ax.tick_params(axis='x', rotation=45)
        
    plt.tight_layout()
    plot_path = f"/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/datasets/lab_test_counts_fold_{fold}.png"
    plt.savefig(plot_path)
    print(f"Saved plot to {plot_path}")

if __name__ == '__main__':
    
    from torch.utils.data import DataLoader
    
    for lab_results_selection in [['Troponin'], ['Potassium'], ['Creatinine'], LabResultsSelection.ALL]:
        dataset = KlinikumNonInvasiveDataset(setting=TrainSetting.TRAIN, lab_results_selection=lab_results_selection, severity=(50,90))
    
        loader = DataLoader(
                    dataset,
                    batch_size=10,
                    shuffle=True,
                    drop_last=False,
                    num_workers=8,
                    pin_memory=True,
                    collate_fn=dataset.collate_fn,
                )
        for i, b in enumerate(loader):
            print(b['lab_results']['test_idxs'])
            if i == 5:
                break            
        
                
    
