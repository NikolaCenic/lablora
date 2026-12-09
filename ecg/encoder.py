from ecg.constants import ECGEncoderType, ECGCheckpoint, ECGTokens, AdapterType, OTIS_V2_CHKPT, HUBERT_MODELS
import yaml
import torch
import torch.nn as nn
from typing import Optional
from ecg.otis_v2 import models_encoder 
from ecg.lora_utils import OtisLoRAInjector, HubertLoRAInjector
from timm.layers import trunc_normal_
import os
from omegaconf import OmegaConf
from ecg.utils import ECGTransformHubert, ECGTransform
from transformers import AutoModel
from non_invasive_fusion.constants import HyperNetLayerSelectionStrategy

#from ecg.echoing_ecg.src.model.echoingecg_model import EchoingECG
def has_weights(module: torch.nn.Module) -> bool:
    return any(p.requires_grad for p in module.parameters())

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1_000_000

def load_otis_v2(cfg):
    
    
        input_size = (1, 12, 500 * cfg.seconds)
        patch_size = [1, 24]
        size = cfg.get("size", "base")
        num_classes = 0
        


        model = models_encoder.__dict__[f'otis_{size}'](
        input_size=input_size,
        patch_size=patch_size,
        num_classes=num_classes,
        drop_path_rate=cfg.get("drop_path", 0.1),
        global_pool=False,
        attention_pool=False,
        return_all = True,
        masking_blockwise=False,
        mask_ratio=0,
        mask_c_ratio=0,
        mask_t_ratio=0,
        rope_theta=cfg.get('rope_theta', 200000.0),
        qk_norm=cfg.get('qk_norm', False),
        attention_sink=cfg.get('attention_sink', True),
        num_register_tokens=cfg.get('num_register_tokens', 4)
    )
        
        finetune = OTIS_V2_CHKPT[size][cfg.checkpoint]
        if not os.path.isfile(finetune):
            raise FileNotFoundError('WARNING: YOU ARE NOT LAODING A CHECKPPOINT!')
        checkpoint = torch.load(finetune, map_location='cpu', weights_only=False)
        print("Load pretrained checkpoint from: %s" % finetune)
        if cfg.checkpoint != ECGCheckpoint.DEFAULT:            
            checkpoint_model = {k.replace('model.', ''):v for k, v in  checkpoint['ecg_model'].items()}
            
        else:
            checkpoint_model = checkpoint['model']

        state_dict = model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

        # check if new and old patch_size match
        nb_channels_ckpt = checkpoint_model['patch_embed.proj.weight'].shape[-3]
        nb_channels_model = 1

        checkpoint_patch_size = checkpoint_model['patch_embed.proj.weight'].shape[-2:]
        patch_height_ckpt, patch_width_ckpt = checkpoint_patch_size[0], checkpoint_patch_size[1]
        patch_height_model, patch_width_model = patch_size

        if nb_channels_ckpt != nb_channels_model or patch_height_ckpt != patch_height_model or patch_width_ckpt != patch_width_model:
            new_patch_size = True
            # initialise new patch_embed
            for key in ["patch_embed.proj.weight", "patch_embed.proj.bias", 
                        "patch_embed.norm.weight", "patch_embed.norm.bias"]:
                if key in checkpoint_model:
                    print(f"Removing key {key} from pretrained checkpoint")
                    del checkpoint_model[key]
            print("Initialising new patch_embed")

        # Drop any legacy domain_token keys (no longer part of the architecture)
        checkpoint_model.pop('domain_token', None)

        # handle register_tokens shape mismatch
        if 'register_tokens' in checkpoint_model:
            ckpt_shape = checkpoint_model['register_tokens'].shape
            model_shape = model.register_tokens.shape
            if ckpt_shape != model_shape:
                print(f"Removing key register_tokens from pretrained checkpoint "
                      f"(shape {list(ckpt_shape)} != {list(model_shape)})")
                del checkpoint_model['register_tokens']
                print("Initialising new register_tokens")

        # load pretrained model
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(msg)
        '''
        if args.global_pool:
            assert {'head.weight', 'head.bias', 'fc_norm.weight', 'fc_norm.bias'}.issubset(set(msg.missing_keys))
        elif args.attention_pool:
            assert {'head.weight', 'head.bias', 'fc_norm.weight', 'fc_norm.bias'}.issubset(set(msg.missing_keys))
        else:
            assert {'head.weight', 'head.bias'}.issubset(set(msg.missing_keys))
        '''
        # manually initialise fc layer
        if not isinstance(model.head, nn.Identity):
            trunc_normal_(model.head.weight, std=0.01)
        print('OTIS V2 Loaded!')
        return model
    

class ECGEncoder(nn.Module):
    def __init__(self, cfg, adapters_cfg=None):
        super().__init__()
        self.ecg_encoder_type = cfg.encoder_type
        self.adapters_cfg = adapters_cfg
        self.adapters_set = False
        if self.ecg_encoder_type == ECGEncoderType.OTIS_V2:
            self.encoder = load_otis_v2(cfg)
            self.patch_size = cfg.get("patch_size", [1, 24]) 
            self.out_dim = self.encoder.embed_dim
            self.num_of_states = len(self.encoder.blocks)
        elif self.ecg_encoder_type == ECGEncoderType.HUBERT:
            size = cfg.get("size", "base")
            model_info = HUBERT_MODELS[size]
            self.out_dim = model_info['embed_dim']
            self.num_of_states = model_info['layers']
            self.encoder = AutoModel.from_pretrained(f"Edoardo-BS/hubert-ecg-{size}", trust_remote_code=True, mask_time_prob=0.0)
        else:
            raise ValueError("Wrong Model")
        
        
        
        if self.adapters_cfg is not None:
            self.setup_adapters(scalling=1.0)
            self.num_of_states = len(self.encoder.layers)

        if cfg.freeze:
            self.freeze()
            
    def setup_adapters(self, scalling):
        if not self.adapters_set:
            if self.adapters_cfg.type == AdapterType.LORA:
                if self.ecg_encoder_type == ECGEncoderType.OTIS_V2:
                    self.encoder = OtisLoRAInjector(
                        self.encoder,
                        layers=self.adapters_cfg.layer_selection_strategy,
                        scaling=scalling,
                    )
                elif self.ecg_encoder_type == ECGEncoderType.HUBERT:
                    self.encoder = HubertLoRAInjector(
                        self.encoder,
                        layers=self.adapters_cfg.layer_selection_strategy,
                        scaling=scalling,
                    )
                self.adapters_set = True
            elif self.adapters_cfg.type == AdapterType.MORA:
                raise NotImplementedError()
            else:
                raise ValueError()
        else:
            if self.adapters_cfg.type == AdapterType.LORA:
                self.encoder.scaling = scalling

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.eval()
        print('ECGEncoder frozen!')

    def forward_with_adapters(
        self,
        x,
        scalling: float,
        tokens_to_use: ECGTokens = ECGTokens.ALL,
        A: Optional[torch.Tensor] = None,
        B: Optional[torch.Tensor] = None,
    ):
        self.setup_adapters(scalling=scalling)
        with self.encoder.adapters(A=A, B=B, bs=x.shape[0]):
            out = self.forward(x, tokens_to_use=tokens_to_use)
        return out
    
    def forward(self, x, tokens_to_use:ECGTokens=ECGTokens.ALL):
        if self.ecg_encoder_type == ECGEncoderType.OTIS_V2:
            tokens =  self.encoder(x)
            if tokens_to_use == ECGTokens.ALL:
                tokens = tokens
            elif tokens_to_use == ECGTokens.CLS:
                tokens = tokens[:, 0].unsqueeze(1)
            elif tokens_to_use == ECGTokens.PATCH:
                tokens = tokens[:, 1+self.encoder.num_register_tokens:]
        elif self.ecg_encoder_type == ECGEncoderType.HUBERT:
            out = self.encoder(x)
            tokens = getattr(out, "last_hidden_state", out)
            if tokens_to_use == ECGTokens.CLS:
                tokens = tokens.mean(dim=1, keepdim=True)
        return tokens





    
if __name__ == '__main__':
 
    encoder_type = ECGEncoderType.OTIS_V2
    # encoder_type = ECGEncoderType.HUBERT
    layer_selection_strategy = HyperNetLayerSelectionStrategy.ALL
    layer_selection_strategy = [2, 5, 6, 1000]
    cfg = OmegaConf.create({
        'encoder_type': encoder_type,
        'size': 'large',
        'seconds': 10,
        'tokens_to_use': ECGTokens.CLS,
        'checkpoint': ECGCheckpoint.DEFAULT,
        'freeze': True,
    })
    adapters_cfg = OmegaConf.create({'type': AdapterType.LORA, 'layer_selection_strategy': layer_selection_strategy})
    
    ecg_encoder = ECGEncoder(cfg=cfg, adapters_cfg=adapters_cfg)
    bs =2
    x = torch.rand(bs,1, 12,5000)
    modules = 3
    if encoder_type == ECGEncoderType.OTIS_V2:    
        transform = ECGTransform()
        x = torch.stack([transform(ecg) for ecg in x])
        print(x.shape)
    else:
        transform = ECGTransformHubert()
        x = torch.stack([transform(ecg, fs=500) for ecg in x])
        print(x.shape)
        
    num_layers = 24
    print(num_layers)
    A = torch.rand(bs, num_layers, modules, ecg_encoder.out_dim, 32)
    B = torch.rand(bs, num_layers, modules, 32, ecg_encoder.out_dim)
    y = ecg_encoder.forward_with_adapters(x, scalling=1, A=A, B=B) 
    print(y.shape)
    
