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



class KlinikumFiles(str, Enum):
    LAB_TESTS = '/opt/data/CATHLAB/XA_LAB_Study_Values.csv'
    LAB_TEST_TRANSLATION_TIMELINE_AND_OCC = '/home/nikolac/non-invasive-stenosis-cls/lab_test_translation_timeline_and_occurance.json'
    ANGIO_ECG_MATCH = '/home/nikolac/stenosis-classification/stenosis_classification/data_scripts/Matched Data/ecg_angio_match.csv'

    

    
RAW_LABELS_CSV = "/home/nikolac/lablora/non_invasive_fusion/data/XA_Angio_data.csv"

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