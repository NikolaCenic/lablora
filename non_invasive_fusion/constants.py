from enum import Enum

class Modalities(str, Enum):
    LAB = "lab"
    REPORT = "report"
    ECHO = "echo"
    ECG = "ecg"
    ANGIO = "angio"

class Approach(str, Enum):
    ECG_LORA = 'ecg_lora'
    CONCAT_FUSER_LORA = 'fusion_transformer'
    ADAPTERS = 'adapters'
    

    
class HyperNetLayerSelectionStrategy(str, Enum):
    LAST = 'last'
    ALL = 'all'

class TrainDatasets(str, Enum):
    KLINIKUM = "klinikum"


class TrainSetting(str, Enum):
    TRAIN = "train"
    VAL = "validate"
    TEST = "test"



RELEVANT_LAB_TEST =  {
    "Creatinine":'50912',
    "Potassium":'50971',
    "Troponin":'51003',
}

class KlinikumFiles(str, Enum):
    LAB_TESTS = '/opt/data/CATHLAB/XA_LAB_Study_Values.csv'
    ANGIO_ECG_MATCH = '/home/nikolac/stenosis-classification/stenosis_classification/data_scripts/Matched Data/ecg_angio_match.csv'

    

    
RAW_LABELS_CSV = "/home/nikolac/lablora/non_invasive_fusion/data/XA_Angio_data.csv"

class LabResultsSelection(str, Enum):
    ALL = 'all'
    RANDOM_SELECTION = 'random_selection'
    ONE = 'one'
    TROPONIN = 'Troponin'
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