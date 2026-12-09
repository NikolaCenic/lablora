from enum import Enum

class ECGEncoderType(str,Enum):
    OTIS_V2= 'otis_v2'
    HUBERT = 'hubert'    
    
class ECGTokens(str, Enum):
    CLS = "cls"
    ALL = "all"
    PATCH = "patch"
    
class ECGCheckpoint(str,Enum):
    DEFAULT = 'default'
    STENOSIS = 'stenosis'
    
OTIS_V2_CHKPT = {
    'base': {
        ECGCheckpoint.DEFAULT: '/home/nikolac/non-invasive-stenosis-cls/ecg/otis_weights/otisv2_base.pth',
        ECGCheckpoint.STENOSIS: '/home/nikolac/stenosis-classification/stenosis_classification/clip/clip-models/2026-11-30 15:33:25_CovU_otis_v2_MIL-CLIP_1/ecg_last.pt',
    },
    'small':{ECGCheckpoint.DEFAULT:'/home/nikolac/non-invasive-stenosis-cls/ecg/otis_weights/scaling_small_116M.pth'},
    'large': {
        ECGCheckpoint.DEFAULT: '/home/nikolac/non-invasive-stenosis-cls/ecg/otis_weights/scaling_large_116M.pth',
    },
    'huge': {
        ECGCheckpoint.DEFAULT: '/home/nikolac/non-invasive-stenosis-cls/ecg/otis_weights/scaling_huge_116M.pth',
    },
}

HUBERT_MODELS = {
    'small': {'layers': 8, 'embed_dim': 512},   # 30M Params
    'base': {'layers': 12, 'embed_dim': 768},   # 93M params
    'large': {'layers': 16, 'embed_dim': 960},  # 188M params
}
class AdapterType(str, Enum):
    LORA = 'lora'
    MORA = 'mora'
    
LEAD_NAMES = [
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6",
]