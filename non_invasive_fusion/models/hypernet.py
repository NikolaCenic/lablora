import logging

import torch
import torch.nn as nn

from non_invasive_fusion.constants import HyperNetModelSize,MergeAdapters, MergeAdapters

import math
from typing import Optional

logger = logging.getLogger()

def kaiming_uniform_manual_(tensor, fan_in):
    gain = math.sqrt(2.0/(1 + 5))
    bound = gain*math.sqrt(3.0/fan_in)
    with torch.no_grad():
        tensor.uniform_(-bound, bound)   
        
class MLPResidualBlock(nn.Module):
    def __init__(
        self, input_size, hidden_size, output_size, pre_layer_norm, post_dropout, dropout=0.05
    ):
        super().__init__()
        layers = []
        if pre_layer_norm:
            layers.append(nn.LayerNorm(input_size))
        layers += [
            nn.Linear(input_size, hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size),
            nn.SiLU(),
        ]
        if post_dropout:
            layers.append(nn.Dropout(dropout))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.mlp(x)



def lora_tensor_dict_to_param_dict(lora_tensor_dict, requires_grad):
    return nn.ParameterDict(
        {
            "A": nn.ParameterDict(
                {
                    k: nn.Parameter(v, requires_grad)
                    for k, v in lora_tensor_dict["A"].items()
                }
            ),
            "B": nn.ParameterDict(
                {
                    k: nn.Parameter(v, requires_grad)
                    for k, v in lora_tensor_dict["B"].items()
                }
            ),
        }
    )


def init_uniform(m):
    if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        fan_in = m.weight[0].numel()          # in_features (* kernel size for convs)
        gain = math.sqrt(2.0 / (1 + 5))          # kaiming gain for a=sqrt(5)
        bound = gain * math.sqrt(3.0 / fan_in)
        nn.init.uniform_(m.weight, -bound, bound)
        if m.bias is not None:
            nn.init.uniform_(m.bias, -bound, bound)
            

class HyperModulator(nn.Module):
    def __init__(
        self,
        
        in_dim:int,
        out_dim:int, 
        rank:int, 
        model_size:HyperNetModelSize,
        num_of_adapters:int, 
        layer_emb_dim,
        module_emb_dim,
        num_of_encoder_layers:int, 
        merge_adapters:MergeAdapters,
        max_norm:Optional[int],
        
        head_in_size: int = 512,
        head_use_bias: bool = False,
        dropout:float=0.05,
        device:str='cuda',
        zero_init_head: bool = False,
        norm_type: str = 'max_norm',
        init_betas_as_ones: bool = False
        ):
        super().__init__()
        self.max_norm =  None if max_norm is None or max_norm == "None" else float(max_norm)
        self.norm_type = norm_type
        self.init_betas_as_ones = init_betas_as_ones
        
        self.shared_AB_head =  model_size != HyperNetModelSize.L
        self.autoreg_gen = model_size == HyperNetModelSize.S
        self.zero_init_head = zero_init_head
        
        self.rank = rank
        self.merge_adapters = merge_adapters
        self.num_of_encoder_layers = num_of_encoder_layers
        self.num_of_adapters = num_of_adapters
        self.layer_emb_dim = layer_emb_dim 
        self.module_emb_dim = module_emb_dim
        self.device = device
        self.in_features, self.out_features = out_dim, out_dim
       
        self.layer_emb = nn.Embedding(self.num_of_encoder_layers, self.layer_emb_dim)
        self.module_emb = nn.Embedding(self.num_of_adapters, self.module_emb_dim)
    
        mlp_inp_size =  self.layer_emb_dim + self.module_emb_dim  + in_dim

        self.mixer = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(mlp_inp_size, mlp_inp_size * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_inp_size * 4, mlp_inp_size),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.mlp1 = MLPResidualBlock(
            mlp_inp_size,
            mlp_inp_size * 4,
            mlp_inp_size,
            pre_layer_norm=True,
            post_dropout=True,
            dropout=dropout,
        )
        self.mlp2 = MLPResidualBlock(
            mlp_inp_size,
            mlp_inp_size * 4,
            mlp_inp_size,
            pre_layer_norm=True,
            post_dropout=True,
            dropout=dropout,
        )

        
        self.mlp3 = nn.Sequential(
            nn.LayerNorm(mlp_inp_size),
            nn.Linear(mlp_inp_size, mlp_inp_size * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_inp_size * 4, head_in_size),
            nn.SiLU(),
        )

        if self.autoreg_gen:
            # S
            self.pos_emb = nn.Sequential(
                    nn.Embedding(self.rank, mlp_inp_size),
                    nn.LayerNorm(mlp_inp_size),
                )
        # multiple heads, each for a different target module
        if self.shared_AB_head:
            # S and M
            self.out_emb =nn.ParameterDict(
                        dict(
                            # same init as the embedding layer
                            A=nn.Parameter(
                                torch.normal(0, 1, size=(mlp_inp_size,)),
                                requires_grad=True,
                            ),
                            B=nn.Parameter(
                                torch.zeros(mlp_inp_size) if self.zero_init_head else torch.normal(0, 1, size=(mlp_inp_size,)),
                                requires_grad=True,
                            ),
                        )
                    )
            self.out_emb_norm = nn.LayerNorm(mlp_inp_size)

        if not self.shared_AB_head:
            # L
                output_size = (self.rank * (self.in_features + self.out_features))
                if self.autoreg_gen:
                    output_size = self.in_features + self.out_features

        else:
            # S and M
                output_size = self.rank * max(self.in_features, self.out_features)
                if self.autoreg_gen:
                    output_size = max(self.in_features, self.out_features)

        logger.debug(f"head_in_size: {head_in_size}, output_size: {output_size}")
        logger.debug(f"head_use_bias: {head_use_bias}")
        
        self.alphas = nn.Parameter(torch.ones(num_of_encoder_layers, num_of_adapters))
        self.betas = nn.Parameter(
            torch.ones(num_of_encoder_layers, num_of_adapters) if init_betas_as_ones else torch.zeros(num_of_encoder_layers, num_of_adapters)
        )
        
        layer = nn.Linear(
                head_in_size, output_size, bias=head_use_bias, device=device
            )

        # 1. Fix standard deviation by using LoRA output dimension instead of head_in_size
        fan_in = max(in_dim, out_dim) if self.shared_AB_head else out_dim
        kaiming_uniform_manual_(layer.weight, fan_in)
        if head_use_bias:
            kaiming_uniform_manual_(layer.bias, fan_in)

        if not self.shared_AB_head:
            if self.zero_init_head:
                with torch.no_grad():
                    # B is the first in_features*rank features. Initialize them to zero so B starts at zero.
                    layer.weight[:self.in_features*self.rank].zero_()
                    if head_use_bias:
                        layer.bias[:self.in_features*self.rank].zero_()

        self.head = layer
        self.split_shapes = (self.in_features*self.rank, self.out_features*self.rank)
        
        if self.merge_adapters in [MergeAdapters.ATTENTION_LINEAR, MergeAdapters.ATTENTION_MHA]:
            self.attn_net = nn.Sequential(
                nn.Linear(in_dim, in_dim // 2),
                nn.SiLU(),
                nn.Linear(in_dim // 2, 1)
            )
            if self.merge_adapters == MergeAdapters.ATTENTION_MHA:
                self.mha = nn.MultiheadAttention(embed_dim=in_dim, num_heads=4, batch_first=True, dropout=dropout)
                
        

    def _get_A_and_B(self, x):
        x = x.flatten(0, 1)
        B= x.shape[0] # x is bs*num_of_lab_tests, 192
        L, M= self.num_of_encoder_layers, self.num_of_adapters # 1 or 12, 3, Rank, 192
        device = x.device
        
        layer_ids = torch.arange(L, device=device).repeat_interleave(M)  # [L*M]
        adapter_ids = torch.arange(M, device=device).repeat(L)           # [L*M]
        
        layer_e = self.layer_emb(layer_ids)
        mod_e = self.module_emb(adapter_ids)
        cond = torch.cat([layer_e, mod_e], dim=-1)  # [L*M, cond_dim]
        n = L * M
        x_exp = x.unsqueeze(1).expand(B, n, -1) #bs*num_of_lab_tests, L*M, 192
        cond_exp = cond.unsqueeze(0).expand(B, n, -1)  #bs*num_of_lab_tests, L*M, 
        cat_emb = torch.cat([x_exp, cond_exp], dim=-1).reshape(B * n, -1)
        mlp_inp = self.mixer(cat_emb)

        mlp_out = self.mlp1(mlp_inp)
        if not self.shared_AB_head:

            head_out = self.head(self.mlp3(self.mlp2(mlp_out)))
            splitted_out = torch.split(
                    head_out, self.split_shapes, dim=-1
                )

        else:
            # head outputs either A or B
            splitted_out = []
            for out_emb, num_features in zip(
                self.out_emb.values(),
                [self.in_features, self.out_features],
            ):
                head_in = self.mlp2(mlp_out + self.out_emb_norm(out_emb))
                if not self.autoreg_gen:
                    # M
                    head_out = self.head(self.mlp3(head_in))
                    head_out = head_out.view(B*L*M, self.rank, -1)
                    head_out = head_out[..., :num_features]
                    head_out = head_out.reshape(B*L*M, self.rank * num_features)
                else:
                    # S
                    head_in = head_in.unsqueeze(1).expand(-1, self.rank, -1)
                    pos_emb = self.mlp2(
                        self.pos_emb(
                            torch.arange(self.rank, device=self.device)
                        ).unsqueeze(0)
                    )
                    head_in = head_in + pos_emb

                    head_out = self.head(self.mlp3(head_in))
                    head_out = head_out[..., :num_features]
                    head_out = head_out.reshape(B*L*M, self.rank * num_features)

                splitted_out.append(head_out)
        B_out, A_out = splitted_out
        B_out = B_out.view(B, L, M, self.in_features, self.rank)
        A_out = A_out.view(B, L, M, self.rank, self.out_features)
        
        if self.norm_type == 'norm_1':
            A_out = torch.nn.functional.normalize(A_out, p=2.0, dim=-1)
            B_out = torch.nn.functional.normalize(B_out, p=2.0, dim=-2)
        elif self.max_norm is not None and not math.isnan(self.max_norm):
            A_norms = torch.linalg.norm(A_out, dim=(-2, -1), keepdim=True)
            A_out = A_out * torch.clamp(self.max_norm / (A_norms + 1e-8), max=1.0)
            
            B_norms = torch.linalg.norm(B_out, dim=(-2, -1), keepdim=True)
            B_out = B_out * torch.clamp(self.max_norm / (B_norms + 1e-8), max=1.0)
        
        return A_out, B_out
    def forward(self, x, mask=None):
        bs, num_tests =x.shape[:2]
        A, B = self._get_A_and_B(x)

        B = B * self.betas.view(1, self.num_of_encoder_layers, self.num_of_adapters, 1, 1)
        A = A * self.alphas.view(1, self.num_of_encoder_layers, self.num_of_adapters, 1, 1)
        
        B = B.unflatten(0, (bs, num_tests))
        A = A.unflatten(0, (bs, num_tests))
          
        if mask is not None:
                    valid_count = (~mask).sum(dim=1).view(bs, 1, 1, 1, 1)
                    valid_count = torch.clamp(valid_count, min=1.0) # avoid div by zero
                    B = B.clone()
                    A = A.clone()
                    B[mask] = 0
                    A[mask] = 0
        else:
                    valid_count = num_tests
        
        if self.merge_adapters in [MergeAdapters.MEAN, MergeAdapters.CLS_MEAN]:
                    B = B.sum(dim=1) / valid_count
                    A = A.sum(dim=1) / valid_count
        elif self.merge_adapters == MergeAdapters.RANK_STACK:
                    B = B.moveaxis(1, -1).flatten(-2, -1) 
                    A = A.moveaxis(1, -2).flatten(-3, -2)
                    B = B / valid_count
        elif self.merge_adapters in [MergeAdapters.ATTENTION_LINEAR, MergeAdapters.ATTENTION_MHA]:
                    if self.merge_adapters == MergeAdapters.ATTENTION_MHA:
                        x, _ = self.mha(x, x, x, key_padding_mask=mask)
                    scores = self.attn_net(x)
                    if mask is not None:
                        scores = scores.masked_fill(mask.unsqueeze(-1), -float('inf'))
                    attn_weights = torch.softmax(scores, dim=1)
                    attn_weights_A = attn_weights.view(bs, num_tests, 1, 1, 1, 1)
                    attn_weights_B = attn_weights.view(bs, num_tests, 1, 1, 1, 1)
                    A = (A * attn_weights_A).sum(dim=1)
                    B = (B * attn_weights_B).sum(dim=1)
                    
        return A, B  # A: [BS, L, M, R, d], B: [BS, L, M, d, R]

if __name__ == '__main__':
    ms = HyperNetModelSize.S
    model = HyperModulator(in_dim=192,
                           out_dim=193,
                           rank=64,
                           model_size=ms,
                           num_of_adapters=3,
                           layer_emb_dim=32,
                           module_emb_dim=16,
                           num_of_encoder_layers=12,
                           merge_adapters=MergeAdapters.RANK_STACK,
                           max_norm=None,
                           device='cpu')

