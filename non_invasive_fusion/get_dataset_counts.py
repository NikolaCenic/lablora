import os
import json
import pandas as pd
from non_invasive_fusion.datasets.klinikum import KlinikumNonInvasiveDataset
from non_invasive_fusion.constants import TrainSetting, KLINIKUM_SPLITS

THRESHOLDS = [(0,100),(0,90), (0,70),(25, 90), (0,50),(25, 70), (50, 90), (50, 70), (50,50),(75, 75)]

def check_time_diffs(fold=0):
    import numpy as np
    from non_invasive_fusion.constants import KlinikumFiles
    from non_invasive_fusion.datasets.klinikum import load_lab_test_translation, RELEVANT_LAB_TEST
    
    time_diffs = []
    lab_test_translation = load_lab_test_translation()
    
    def translate_label(label):
        label = label.replace('\xa0', '').replace('---', '').strip()
        if label not in lab_test_translation:
            return 'unknown'
        return lab_test_translation[label]

    for setting in [TrainSetting.TRAIN, TrainSetting.VAL, TrainSetting.TEST]:
        data = pd.read_csv(KLINIKUM_SPLITS[setting](fold))[['angio_key', 'annotation']].drop_duplicates()
        angio_ecg_match = pd.read_csv(KlinikumFiles.ANGIO_ECG_MATCH)[['angio_key','ecg_datetime', 'ecg_file']]
        data = data.merge(angio_ecg_match)
        lab_results = pd.read_csv(KlinikumFiles.LAB_TESTS)
        lab_results['LABDatum'] = pd.to_datetime(lab_results['LABDatum'])
        lab_results['XA_Date'] = pd.to_datetime(lab_results['XA_Date'])
        lab_results = lab_results[lab_results['LABDatum'] < lab_results['XA_Date']]
        data = data.merge(lab_results, left_on = 'angio_key', right_on = 'XA_Study_name')
        
        data['LABEL'] = data['LABEL'].apply(translate_label)
        
        for (xa_key, ecg_file), group_data in data.groupby(['angio_key', 'ecg_file']):
            group_data['LABDatum'] = pd.to_datetime(group_data['LABDatum'])
            group_data['XA_Date'] = pd.to_datetime(group_data['XA_Date'])
            group_data['ecg_datetime'] = pd.to_datetime(group_data['ecg_datetime'])
            
            group_data = group_data[group_data['LABDatum'] < group_data['XA_Date']]
            group_data = group_data[group_data['ecg_datetime'] < group_data['XA_Date']]
            
            group_data['abs_time_diff'] = (group_data['LABDatum'] - group_data['ecg_datetime']).abs()
            group_data['signed_time_diff'] = (group_data['LABDatum'] - group_data['ecg_datetime'])
            
            group_data = group_data[group_data['LABEL'].isin(RELEVANT_LAB_TEST.keys())]
            group_data = group_data[group_data['VALUE'].notna()]
            if group_data.empty:
                continue
                
            closest_idx = group_data.groupby('LABEL')['abs_time_diff'].idxmin()
            closest_tests = group_data.loc[closest_idx]
            
            time_diffs.extend(closest_tests['signed_time_diff'].dt.total_seconds().tolist())
            
    time_diffs = np.array(time_diffs) / 3600.0 / 24.0 # to days
    abs_time_diffs = np.abs(time_diffs)
    
    before_ecg = time_diffs[time_diffs < 0]
    after_ecg = time_diffs[time_diffs > 0]
    
    print(f"Time differences for fold {fold} (in days):")
    print(f"Max absolute diff: {np.max(abs_time_diffs):.2f} days")
    print(f"Mean absolute diff: {np.mean(abs_time_diffs):.2f} days")
    print(f"Median absolute diff: {np.median(abs_time_diffs):.2f} days")
    print(f"Std absolute diff: {np.std(abs_time_diffs):.2f} days")
    if len(before_ecg) > 0:
        print(f"Max time lab test was BEFORE ECG: {np.abs(np.min(before_ecg)):.2f} days")
    if len(after_ecg) > 0:
        print(f"Max time lab test was AFTER ECG: {np.max(after_ecg):.2f} days")

def compute_demographics(fold=0):
    import numpy as np
    import wfdb
    from non_invasive_fusion.constants import KlinikumFiles
    
    unique_patients = {} # angio_key -> {'age': int, 'gender': str}
    
    for setting in [TrainSetting.TRAIN, TrainSetting.VAL, TrainSetting.TEST]:
        data = pd.read_csv(KLINIKUM_SPLITS[setting](fold))[['angio_key', 'annotation']].drop_duplicates()
        angio_ecg_match = pd.read_csv(KlinikumFiles.ANGIO_ECG_MATCH)[['angio_key', 'ecg_file']]
        data = data.merge(angio_ecg_match)
        
        for xa_key, group_data in data.groupby('angio_key'):
            if xa_key in unique_patients:
                continue
            
            # Read first available ECG for this patient to extract demographics
            ecg_file = group_data.iloc[0]['ecg_file']
            try:
                record = wfdb.rdrecord(ecg_file)
                comments = record.comments[0] if record.comments else ""
                
                # Parse '<age>: X <sex>: Y'
                age = -1
                gender = 'Unknown'
                if '<age>:' in comments:
                    age_str = comments.split('<age>:')[1].split('<sex>:')[0].strip()
                    age = int(age_str) if age_str.lstrip('-').isdigit() else -1
                if '<sex>:' in comments:
                    gender = comments.split('<sex>:')[1].strip()
                    
                unique_patients[xa_key] = {'age': age, 'gender': gender}
            except Exception as e:
                pass
                
    ages = [p['age'] for p in unique_patients.values() if p['age'] != -1]
    genders = [p['gender'] for p in unique_patients.values() if p['gender'] not in ['?', 'Unknown', '']]
    
    print(f"Demographics for fold {fold}:")
    print(f"Total unique patients: {len(unique_patients)}")
    
    if ages:
        print(f"Age - Mean: {np.mean(ages):.2f}, Std: {np.std(ages):.2f}, Min: {np.min(ages)}, Max: {np.max(ages)}")
    else:
        print("Age: Not available")
        
    if genders:
        from collections import Counter
        gender_counts = Counter(genders)
        print(f"Gender distribution: {dict(gender_counts)}")
    else:
        print("Gender: Not available")
        
    print("BMI: Not available in the dataset (ECG headers/Lab tests).")

def compute_lab_availability(fold=0):
    from non_invasive_fusion.constants import TrainSetting
    from non_invasive_fusion.datasets.klinikum import KlinikumNonInvasiveDataset
    
    total_samples = 0
    counts = {
        'Troponin': 0,
        'Creatinine': 0,
        'Potassium': 0,
        'All_Three': 0
    }
    
    for setting in [TrainSetting.TRAIN, TrainSetting.VAL, TrainSetting.TEST]:
        # use_lab_tests is True by default, require_all_tests=False ensures we get all samples even if missing some tests
        ds = KlinikumNonInvasiveDataset(
            setting=setting, 
            lab_results_selection=['All'], 
            severity=0, 
            fold=fold,
            require_all_tests=False
        )
        total_samples += len(ds.samples)
        
        for s in ds.samples:
            lab_names = [lab['name'] for lab in s['lab_results']]
            has_trop = 'Troponin' in lab_names
            has_crea = 'Creatinine' in lab_names
            has_pot = 'Potassium' in lab_names
            
            if has_trop: counts['Troponin'] += 1
            if has_crea: counts['Creatinine'] += 1
            if has_pot: counts['Potassium'] += 1
            if has_trop and has_crea and has_pot: counts['All_Three'] += 1
            
    print(f"\nLab test availability (out of {total_samples} total samples):")
    for k, v in counts.items():
        pct = (v / total_samples) * 100 if total_samples > 0 else 0
        print(f"{k}: {v} ({pct:.2f}%)")

def count_total_patients():
    def count_file(csv_file):
        data = pd.read_csv(csv_file)
        print(len(data['angio_key'].unique()))
    fold = 0
    count_file(KLINIKUM_SPLITS[TrainSetting.TRAIN](fold))
    count_file(KLINIKUM_SPLITS[TrainSetting.VAL](fold))
    count_file(KLINIKUM_SPLITS[TrainSetting.TEST](fold))
    

def get_counts():
    results = {
        'Train + Valid': {'patients': set(), 'samples': set(), 'thresholds': {t: {'0': 0, '1': 0} for t in THRESHOLDS}},
        'Test': {'patients': set(), 'samples': set(), 'thresholds': {t: {'0': 0, '1': 0} for t in THRESHOLDS}},
    }
    
    for split_name, settings in [('Train + Valid', [TrainSetting.TRAIN, TrainSetting.VAL]), ('Test', [TrainSetting.TEST])]:
        for setting in settings:
            ds_base = KlinikumNonInvasiveDataset(setting=setting, lab_results_selection=['All'], severity=0, fold=0)
            for s in ds_base.samples:
                sample_id = f"{s['xa_key']}_{s['ecg']}"
                results[split_name]['patients'].add(s['xa_key'])
                results[split_name]['samples'].add(sample_id)
                
            for t in THRESHOLDS:
                ds_t = KlinikumNonInvasiveDataset(setting=setting, lab_results_selection=['All'], severity=t, fold=0)
                bal = ds_t.get_dataset_balance()[0][1]
                results[split_name]['thresholds'][t]['0'] += bal['0']
                results[split_name]['thresholds'][t]['1'] += bal['1']
                
    def format_row(name, data):
        patients = len(data['patients'])
        samples = len(data['samples'])
        thresh_strs = []
        for t in THRESHOLDS:
            thresh_strs.append(f"{data['thresholds'][t]['0']} / {data['thresholds'][t]['1']}")
        
        return f"{name} & {patients} & {samples} & " + " & ".join(thresh_strs) + " \\\\"
        
    print(format_row('Train + Valid', results['Train + Valid']))
    print(format_row('Test', results['Test']))
    
    total_data = {
        'patients': results['Train + Valid']['patients'].union(results['Test']['patients']),
        'samples': results['Train + Valid']['samples'].union(results['Test']['samples']),
        'thresholds': {t: {'0': 0, '1': 0} for t in THRESHOLDS}
    }
    for t in THRESHOLDS:
        total_data['thresholds'][t]['0'] = results['Train + Valid']['thresholds'][t]['0'] + results['Test']['thresholds'][t]['0']
        total_data['thresholds'][t]['1'] = results['Train + Valid']['thresholds'][t]['1'] + results['Test']['thresholds'][t]['1']
        
    print(format_row('Total', total_data))
    
    csv_data = []
    def add_to_csv(name, data):
        row = {'Set': name, 'Patients': len(data['patients']), 'Samples': len(data['samples'])}
        for t in THRESHOLDS:
            thresh_name = f"{t[0]} / {t[1]}"
            row[f"Negative ({thresh_name})"] = data['thresholds'][t]['0']
            row[f"Positive ({thresh_name})"] = data['thresholds'][t]['1']
        csv_data.append(row)
        
    add_to_csv('Train + Valid', results['Train + Valid'])
    add_to_csv('Test', results['Test'])
    add_to_csv('Total', total_data)
    
    df = pd.DataFrame(csv_data)
    csv_path = 'dataset_counts.csv'
    df.to_csv(csv_path, index=False)
    print(f"Saved CSV to {csv_path}")

if __name__ == '__main__':
    check_time_diffs(fold=0)
    compute_demographics(fold=0)
    compute_lab_availability(fold=0)
    get_counts()
    count_total_patients()