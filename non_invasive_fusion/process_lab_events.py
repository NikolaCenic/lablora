import pandas as pd
from tqdm import tqdm
import os
from tqdm import tqdm
BASE_PATH = '/opt/data/mimic/hosp'

def process_labevents():
    print('Loading all lab events...')
    lab = pd.read_csv(os.path.join(BASE_PATH, 'labevents.csv.gz'))
    lab_desc = pd.read_csv(os.path.join(BASE_PATH, 'd_labitems.csv.gz'))
    print("Data loaded!")
    print(f'Replacing Nans with unknown!')
    lab = lab.merge(lab_desc, on ='itemid')
    print(lab)
    exit()
    lab['hadm_id'] = pd.to_numeric(lab['hadm_id'], errors='coerce').astype('Int64')
    lab = lab.fillna(0)
    print(f'Nans replaced!')
    hadm_id_groups = list(lab.groupby(['subject_id', 'hadm_id']))
    
    outdir = os.path.join(BASE_PATH, 'processed', 'labevents')
    os.makedirs(outdir, exist_ok=True)
    for (subject_id, hadm_id), lab_results in tqdm(hadm_id_groups, total =len(hadm_id_groups), desc = 'Processing lab results'):
        
        outfile = os.path.join(outdir, f'{subject_id}_{hadm_id}.csv')
        lab_results.to_csv(outfile)
        
def add_lab_test_desc():
    lab_desc = pd.read_csv(os.path.join(BASE_PATH, 'd_labitems.csv.gz'))
    outdir = os.path.join(BASE_PATH, 'processed', 'labevents')
    print("Data loaded!")
    print(f'Replacing Nans with unknown!')
    for f in tqdm(os.listdir(outdir)):
        lab_results = pd.read_csv(os.path.join(outdir, f))
        lab_results = lab_results.merge(lab_desc, on ='itemid')
        lab_results.to_csv(os.path.join(outdir, f))
    
if __name__ == '__main__':
    add_lab_test_desc()
    process_labevents()