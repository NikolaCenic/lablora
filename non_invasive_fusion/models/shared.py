import torch
import torch.nn as nn
from ecg.encoder import ECGEncoder
from lab_results.encoder import LabResultsEncoder
from non_invasive_fusion.utils import init_weights
import math

class Shared(nn.Module):
    
    def __init__(self, cfg, num_tasks, create_lab_results_encoder=True):
        super().__init__()
        self.cfg = cfg
        self.approach = cfg.approach
        self.ecg_encoder = ECGEncoder(
                    cfg.ecg_encoder,
                    adapters_cfg=cfg.adapters,
                )
        
        self.ecg_projector = nn.Linear(self.ecg_encoder.out_dim, cfg.embed_dim)

                
                
        if create_lab_results_encoder:
            self.lab_results_encoder = LabResultsEncoder(
                    cfg.lab_results_encoder
                )
            self.lab_results_projector = nn.Linear(self.lab_results_encoder.out_dim, cfg.embed_dim)
        
        
        
        self.classifiers = self.create_classifiers(cfg.embed_dim, num_tasks)
        
    def create_classifiers(self, dim, num_tasks):
        classifiers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 1)
                )
                for _ in range(num_tasks)
            ]
        )
        for cls in classifiers:
            cls.apply(init_weights)
        return classifiers

   
    def count_params(self):
        # print(f'Trainable blocks: {[n for n, p in self.named_parameters() if p.requires_grad]}')
        return sum([p.numel() for p in self.parameters() if p.requires_grad])

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False
        print('Frozen!')
        

    def unfreeze(self):
        for p in self.parameters():
            p.requires_grad = True
        print('Unfrozen!')


    def forward_classifiers(self, x):
        return torch.cat([classifier(x) for classifier in self.classifiers], axis=1)
