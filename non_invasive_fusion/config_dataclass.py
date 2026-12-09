from dataclasses import dataclass, field
from typing import List, Optional, Any, Union
from omegaconf import OmegaConf, ListConfig
from non_invasive_fusion.constants import  Approach, LabResultsSelection, HyperNetLayerSelectionStrategy,MergeAdapters, Optimizer, Scheduler, TrainDatasets, HyperNetModelSize
from ecg.constants import ECGEncoderType, AdapterType,ECGCheckpoint
from lab_results.constants import LabResultsEncoderType



    

@dataclass
class LabResultsConfig:
    encoder_type: LabResultsEncoderType
    freeze: bool
    

@dataclass
class ECGConfig:
    encoder_type: ECGEncoderType
    size: str
    seconds: int
    checkpoint: ECGCheckpoint
    freeze: bool

@dataclass
class FusionEncoderConfig:
    attention_heads: int
    transformer_layers: int
    

@dataclass
class OptimConfig:
    type: Optimizer
    lr: float
    weight_decay: float
    grad_accumulation: int
    grad_clip: float
    scheduler: Scheduler
    warmup_pct: float = 0.3
    lora_reg_weight: float = 0.0
    

    
    
@dataclass
class AdaptersConfig:
    hypernet_model_size: HyperNetModelSize
    type: AdapterType
    layer_selection_strategy: Any
    merge_adapters: MergeAdapters
    scalling: float
    rank: int
    num_of_adapters: int
    layer_emb_dim: int
    module_emb_dim: int
    head_in_size: Optional[int]
    head_use_bias: bool
    dropout: float
    zero_init_head: bool
    max_norm: Any
    norm_type: str
    init_betas_as_ones: bool
@dataclass
class DataConfig:
    source: TrainDatasets
    severity: Any
    num_of_samples: Any
    require_all_tests: bool
    use_lab_tests: bool
    lab_results_selection: LabResultsSelection
    relevant_lab_results: Any
    task: Optional[str]
    num_folds: int = 5

@dataclass
class TrainConfig:
    device: str
    seed: int
    embed_dim: Optional[int]
    weighted_loss: bool
    approach: Approach
    test: bool
    train: bool
    fusion_encoder: Optional[FusionEncoderConfig]
    adapters: Optional[AdaptersConfig]
    ecg_encoder: ECGConfig
    lab_results_encoder: LabResultsConfig
    data: DataConfig
    batch_size: int
    workers: int
    epochs: int
    eval_iterations: int
    compile: bool
    
    optim: OptimConfig
    suffix: Optional[str] = None
    primary_test: Optional[str] = None
    train_ecg_projector: Optional[bool] = True
    train_lab_projectors: Optional[bool] = False
    train_only_classifier: Optional[bool] = False
    unfreeze_mode: Optional[str] = None
    continual_head_mode: Optional[str] = None
    load_ecg_lora: Optional[bool] = False

def load_config(path: str) -> TrainConfig:
    conf = OmegaConf.structured(TrainConfig)
    yaml_conf = OmegaConf.load(path)
    if 'defaults' in yaml_conf:
        del yaml_conf['defaults']
    
    # Handle tasks -> task migration
    if 'data' in yaml_conf:
        if 'tasks' in yaml_conf.data:
            if 'task' not in yaml_conf.data:
                task_val = yaml_conf.data.tasks
                yaml_conf.data.task = task_val[0] if isinstance(task_val, (list, ListConfig)) else task_val
            del yaml_conf.data.tasks
        if 'task' in yaml_conf.data and isinstance(yaml_conf.data.task, (list, ListConfig)):
            yaml_conf.data.task = yaml_conf.data.task[0]

    yaml_dict = OmegaConf.to_container(yaml_conf, resolve=True)
    conf = OmegaConf.merge(conf, yaml_dict)
    return conf
        
    
