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
    BIO_LORD_CLS = 'bio_lord_cls'
    
MASK_LAB_TEST_INDEX = 51