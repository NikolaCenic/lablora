import pandas as pd
import os
import json
from typing import List
from echo_ecg_pretrain.constants import MATCHING_TABLES, TrainDatasets, MatchingModalities, RAW_LABELS_CSV
from pathlib import Path

def extract_ecg_and_angio_data(df:pd.DataFrame):
    ecgs, angios = [], []
    ecg_dir = '/opt/data/ECG/ecg_parsed'
    for _, row in df.iterrows():
        subject_id = row['Study_PID']
        angio_key = row['XA_Study_name']
        
        
        ecg_path = os.path.join(ecg_dir, f'{row["ECG_Study_name"]}.hea')
        if os.path.isfile(ecg_path):
            ecgs.append({'subject_id':subject_id, 'date':row['ECG_Date'], 'path':ecg_path})
        
        angio_dir = os.path.join('/var/DATA/XA_Study_Processed/',angio_key)
        if os.path.isdir(angio_dir) :
            angios.append({'subject_id':subject_id,'angio_key':angio_key, 'date':row['XA_Date'], 'path':angio_dir})
     
    return {'ecgs':ecgs, 'angios':angios}

def extract_ecg_and_echos_data(df:pd.DataFrame):
    ecgs, echos = [], []
    for _, row in df.iterrows():
        subject_id = row['subject_id']
        ecgs.append({'subject_id':subject_id, 'date':row['ecg_date'], 'path':row['ecg_filepath']})
        echos.append({'subject_id':subject_id, 'date':row['echo_date'], 'path':row['echo_filepath'],'type':row['echo_type'], 'view':row['echo_view']})
    return {'ecgs':ecgs, 'echos':echos}


        
def parse_stenosis_labels():
    def parse_stenosis_severity(severity):
        severity = severity.rstrip('%').lstrip('~')
        if severity.isnumeric():
            return int(severity)
        else: #  'WI', 'WUR', 'NV', 'ND'
            return 0 
            
    raw_labels = pd.read_csv(RAW_LABELS_CSV)
    raw_labels['Segment_ID'] = raw_labels['Segment_ID'].astype(int)
    raw_labels = raw_labels[raw_labels['Segment_ID'] <= 16] # for some we have segments 50,51,52
    parsed_labels = {}
    
    for angio_key, segment_labels in raw_labels.groupby('XA_Study_name'):
        parsed_labels[angio_key] = {r['Segment_ID']:parse_stenosis_severity(r['Stenosis']) for _, r in segment_labels.sort_values('Segment_ID').iterrows()}
    os.makedirs('train_files', exist_ok=True)
    
    with open('train_files/stenosis_labels.json', 'w') as f:
        json.dump(parsed_labels, f, sort_keys=True, indent=4)
     
def match_and_unify_data():
    def sanity_check_and_save(data:List[dict], outfile):
        assert all([os.path.exists(f['path']) for f in data])
        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['date'], format='mixed')
        df.drop_duplicates().sort_values(['subject_id', 'date']).reset_index(drop=True).to_csv(outfile)
        
    ecgs = []
    angios = []
    echos = []
    for matching_modalities in MatchingModalities:
        matching_table_data= pd.read_csv(MATCHING_TABLES[TrainDatasets.KLINIKUM][matching_modalities])
    
        if matching_modalities == MatchingModalities.EcgAngio:
            data = extract_ecg_and_angio_data(matching_table_data)
        elif matching_modalities == MatchingModalities.EcgEcho:
            data = {}
            data = extract_ecg_and_echos_data(matching_table_data)
            
        else:
            raise ValueError(f'Modalities {matching_modalities} not supported!')
        
        ecgs.extend(data.get('ecgs', []))
        angios.extend(data.get('angios', []))
        echos.extend(data.get('echos', []))
    
    outdir = 'modalities_files'
    os.makedirs(outdir, exist_ok=True)

    sanity_check_and_save(ecgs, f'{outdir}/ecgs.csv')
    sanity_check_and_save(angios, f'{outdir}/angios.csv')    
    sanity_check_and_save(echos, f'{outdir}/echos.csv')

    #parse_stenosis_labels()
if __name__ == '__main__':
    match_and_unify_data()
