from pathlib import Path
import wfdb
from tqdm import tqdm
import torch
import os
LEADS = ['I', 'II', 'III', 'aVR', 'aVF', 'aVL', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
FS = 500
def process_mimic_ecgs():
    in_dir = '/opt/data/mimic/ecg/raw/files'
    out_dir = '/opt/data/mimic/ecg/processed'
    ecg_files = list(Path(in_dir).rglob("*.hea"))
    for ecg_file in tqdm(ecg_files, total = len(ecg_files), desc = 'Proccessing ECG files'):
        subject_id = ecg_file.parts[-3].lstrip('p')
        hadm_id = ecg_file.parts[-2].lstrip('s')        
        outfile = os.path.join(out_dir, f'p{subject_id}_s{hadm_id}.pt')
        if not os.path.isfile(outfile):
            
            record = wfdb.rdrecord(str(ecg_file).rstrip('.hea'))
            ecg = torch.tensor(record.p_signal, dtype=torch.float32)
            if ecg.shape != (5000,12):
                print(ecg.shape, ecg_file)
            assert record.fs == FS 
            assert record.sig_name == LEADS     
            torch.save(ecg, outfile)
        
if __name__ == '__main__':
    process_mimic_ecgs()