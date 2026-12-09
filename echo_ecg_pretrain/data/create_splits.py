
import pandas as pd
import os
import json
import logging
from collections import Counter
from echo_ecg_pretrain.constants import TrainSetting, Modalities, MODALITIES_DATA_PATHS, STENOSIS_LABELS_PATH
import random
from typing import List

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def analyze_set(all_data:pd.DataFrame, subject_ids:List[str], setting:TrainSetting):
    set = all_data[all_data['subject_id'].isin(subject_ids)]
    severities= [angio_data['label'].max() for _, angio_data in set.groupby('angio_key')]
    logging.info('----------------------------------------------------')
    logging.info(f'{setting.value.capitalize()} analyzes!')

    logging.info(f'{len(subject_ids)} patients. {len(set["angio_key"].unique())} angio investigations.')
    logging.info(f'Severities count: {Counter(severities)}')
    thresholds = [(0,100),(0,90), (0,70), (50,51), (50, 99), (25, 70), (70, 75)]
    for low, high in thresholds:
        logging.info(f'{low}-{high} 0: {len(list(filter(lambda x: x<=low, severities)))}  1: {len(list(filter(lambda x: x>=high, severities)))}')
    logging.info('----------------------------------------------------')


def create_splits():
    # MERGE DATA

    angio = pd.read_csv(MODALITIES_DATA_PATHS[Modalities.ANGIO])
    ecg = pd.read_csv(MODALITIES_DATA_PATHS[Modalities.ECG])
    echo = pd.read_csv(MODALITIES_DATA_PATHS[Modalities.ECHO])
    echo = echo[echo['type'] == 'TTE']

    data = angio
    data = data.merge(ecg, on='subject_id', suffixes=('_angio', '_ecg'))
    data = data.merge(echo, on='subject_id', suffixes=('', '_echo'))
    data = data[(data['date_angio'] >= data['date_ecg']) & (data['date_angio'] >= data['date']) ]
    print(data.columns)    


    with open(STENOSIS_LABELS_PATH, 'r') as f:
        labels = json.load(f)
        
    def assign_label(angio_key):
        severity_per_segments = labels[angio_key]
        return max(severity_per_segments.values())
    data['label'] =data['angio_key'].apply(assign_label)

    # CATEGORIZE
    low_severity = []
    medium_severity = []
    high_severity = []
    super_high_severity = []
    for sid, sid_data in data.groupby('subject_id'):
        severity = sid_data['label'].max()
        to_store = {'sid':sid, 'severity':severity}
        if severity <= 25:
            low_severity.append(to_store)
        elif severity==50:
            medium_severity.append(to_store)
        elif 75<=severity<=99:
            high_severity.append(to_store)
        elif 100==severity:
            super_high_severity.append(to_store)

    categories = {
        'low': low_severity,
        'medium': medium_severity,
        'high': high_severity,
        'super_high': super_high_severity,
    }
    categories_weights = {
        'low': 0.35,
        'medium': 0.15,
        'high': 0.35,
        'super_high': 0.15,
    }

    for name, items in categories.items():
        logging.info(f'{name} severity cnt: {len(items)}  {Counter(x["severity"] for x in items)}')

    # obtain sets
    test_patients = 200

    val_patients = 100

    test_subject_ids = []
    val_subject_ids = []
    
    random.seed(0)

    for key, severity_category in categories.items():
        random.shuffle(severity_category)
        test_samples_per_category = int(test_patients*categories_weights[key])
        val_samples_per_category = int(val_patients*categories_weights[key])

        subject_ids = [s['sid'] for s in severity_category]
        test_subject_ids.extend(subject_ids[:test_samples_per_category])
        val_subject_ids.extend(subject_ids[test_samples_per_category:test_samples_per_category+val_samples_per_category])
        
    all_subject_ids = set(angio['subject_id'].unique())
    train_subject_ids = list(all_subject_ids - set(test_subject_ids) - set(val_subject_ids))

    split = [{"subject_id":s, "split":split }  for subject_ids, split in [(train_subject_ids, 'train'), (val_subject_ids, 'val'), (test_subject_ids, 'test')] for s in subject_ids ]
    pd.DataFrame(split).to_csv('train_files/splits.csv')

    analyze_set(data, train_subject_ids, TrainSetting.TRAIN)
    analyze_set(data, val_subject_ids, TrainSetting.VAL)
    analyze_set(data, test_subject_ids, TrainSetting.TEST)
    
    
    
if __name__ == '__main__':
    create_splits()