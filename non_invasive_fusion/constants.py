from enum import Enum

class Modalities(str, Enum):
    LAB = "lab"
    REPORT = "report"
    ECHO = "echo"
    ECG = "ecg"
    ANGIO = "angio"

class Approach(str, Enum):
    ECG_LORA = 'ecg_lora'
    CONCAT = 'concat'
    CONCAT_FUSER_LORA = 'concat_fuser_lora'
    ADAPTERS = 'adapters'
    ADAPTERS_CONCAT_FUSER = 'adapters_concat_fuser'
    

    
class HyperNetLayerSelectionStrategy(str, Enum):
    LAST = 'last'
    ALL = 'all'

class TrainDatasets(str, Enum):
    KLINIKUM = "klinikum"
    MIMIC = "mimic"


class TrainSetting(str, Enum):
    TRAIN = "train"
    VAL = "validate"
    TEST = "test"
    TEST_REAL_WORLD = "test_real_world"


CARDIAC_TASKS =  ['Myocardial Infarction', 'Congestive Heart Failure','Periphral Vascular Disease']
MORTALITY_SPAN_YEARS = 1
MIMIC_TASKS = [*CARDIAC_TASKS,'In-hospital Mortality', f'All-cause Mortality-{MORTALITY_SPAN_YEARS} years']


RELEVANT_LAB_TEST =  {
   # "Lactate":'50813',
    "Creatinine":'50912',
    "Potassium":'50971',
    "Troponin":'51003',
}
class MIMICPaths(str, Enum):
    BASE = "/opt/data/mimic/"
    HOSP = "/opt/data/mimic/hosp"
    NOTE = "/opt/data/mimic/note"
    ECG = "/opt/data/mimic/ecg"
    CXR = "/opt/data/mimic/cxr"
    READY_ECGS = "/opt/data/mimic/ecg/processed"
    READY_DISCHARGE_SUMMARIES = "/opt/data/mimic/note/processed/discharge_summaries"
    READY_LAB_RESULTS = "/opt/data/mimic/hosp/processed/labevents"
    READY_LAB_RESULTS_PER_SUBJECT_ID = "/opt/data/mimic/hosp/processed/labevents_per_subject_id"


MIMIC_SPLITS = {TrainSetting.TRAIN: '/opt/data/mimic/ecg-lab-test/splits/train.csv',
                    TrainSetting.VAL:'/opt/data/mimic/ecg-lab-test/splits/val.csv',
                    TrainSetting.TEST: '/opt/data/mimic/ecg-lab-test/splits/test.csv',}

class MIMICTables(str, Enum):
    DISCHARGE_SUMMARIES = f"{MIMICPaths.NOTE.value}/raw/note/discharge_with_hadmid.csv.gz"
    ICD_DESC =  f"{MIMICPaths.HOSP.value}/d_icd_diagnoses.csv.gz"
    DIAGNOSIS =  f"{MIMICPaths.HOSP.value}/diagnoses_icd.csv.gz"
    
    ADDMISIONS = f"{MIMICPaths.HOSP.value}/admissions.csv.gz"
    PATIENTS = f"{MIMICPaths.HOSP.value}/patients.csv.gz"
    
    LAB_RESULTS = f"{MIMICPaths.HOSP.value}/labevents.csv.gz"
    LAB_RESULTS_DESC = f"{MIMICPaths.HOSP.value}/d_labitems.csv.gz"
    ALL_ECGS = f"{MIMICPaths.ECG.value}/raw/record_list.csv"

    CXR_SPLIT = f"{MIMICPaths.CXR.value}/mimic-cxr-2.0.0-split.csv.gz"
    # CXR_LABELS = f'{MIMICPaths.CXR.value}/mimic-cxr-2.0.0-chexpert.csv.gz'
    CXR_LABELS = f"{MIMICPaths.CXR.value}/processed/mimic_cxr_processed/chest_imagenome-observations.csv"
    CXR_META = f"{MIMICPaths.CXR.value}/mimic-cxr-2.0.0-metadata.csv.gz"



KLINIKUM_TASKS = ['stenosis']
KLINIKUM_SPLITS = {TrainSetting.TEST:lambda fold: '/home/nikolac/stenosis-classification/stenosis_classification/data_scripts/Matched Data/data_resplits/test.csv',
                #TrainSetting.TEST_REAL_WORLD: '/home/nikolac/stenosis-classification/stenosis_classification/data_scripts/Matched Data/data_splits/test_real_world.csv',
                TrainSetting.VAL:lambda fold:f'/home/nikolac/stenosis-classification/stenosis_classification/data_scripts/Matched Data/data_resplits/val_fold_{fold}.csv',
                TrainSetting.TRAIN:lambda fold:f'/home/nikolac/stenosis-classification/stenosis_classification/data_scripts/Matched Data/data_resplits/train_fold_{fold}.csv'}

class KlinikumFiles(str, Enum):
    LAB_TESTS = '/opt/data/CATHLAB/XA_LAB_Study_Values.csv'
    LAB_TEST_TRANSLATION_TIMELINE_AND_OCC = '/home/nikolac/non-invasive-stenosis-cls/lab_test_translation_timeline_and_occurance.json'
    ANGIO_ECG_MATCH = '/home/nikolac/stenosis-classification/stenosis_classification/data_scripts/Matched Data/ecg_angio_match.csv'

    

    
RAW_LABELS_CSV = "/home/nikolac/non-invasive-stenosis-cls/echo_ecg_pretrain/data/raw_data/XA_Angio_data.csv"

class LabResultsSelection(str, Enum):
    ALL = 'all'
    RANDOM_SELECTION = 'random_selection'
    ONE = 'one'
    TROPONIN = 'Troponin'
    LACTATE = 'Lactate'
    CREATININE = 'Creatinine'
    POTASSIUM = 'Potassium'
    
class HyperNetModelSize(str, Enum):
    S = 's'
    M = 'm'
    L = 'l'
    
class MergeAdapters(str, Enum):
    MEAN = 'mean'
    RANK_STACK = 'rank_stack'
    CLS_MEAN = 'cls_mean'
    ATTENTION_LINEAR = 'attention_linear'
    ATTENTION_MHA = 'attention_mha'
    
class Optimizer(str, Enum):
    ADAMW = 'adamw'
    MUON = 'muon'

class Scheduler(str, Enum):
    WARMUP_COSINE = 'warmup_cosine'