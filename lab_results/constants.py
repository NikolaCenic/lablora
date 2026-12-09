from enum import Enum
import torch

class  LabResultsTokensToReturn(str, Enum):
    ALL_STATES = 'all_states'
    LAST_STATE = 'last_state'
    CLS = 'cls'
class LabResultsEncoderType(str,Enum):
    MODERN_BERT = 'modern_bert'
    BIO_LORD = 'bio_lord'
    FOURIER = 'fourier'
    PLE = 'ple'
    MLP = 'mlp'
    BIO_LORD_CLS = 'bio_lord_cls'
    


TROPONIN_LOG1P_MEAN = 0.11738632775013583 
TROPONIN_LOG1P_STD = 0.2978568518597461

TROPONIN_BINS = torch.tensor([0.0, 0.01, 0.04, 0.1, 0.25, 0.4, 0.8, 1.553, 3.0, 5.0])

MASK_LAB_TEST_INDEX = 51