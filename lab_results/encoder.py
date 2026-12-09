import torch.nn as nn
from lab_results.constants import LabResultsEncoderType, LabResultsTokensToReturn
from lab_results.single_lab_encoder import FourierEmbedding, MLPEmbedding, PLEEmbedding, BioLordCls
import torch
from transformers import AutoModelForMaskedLM, AutoModel, AutoTokenizer, DataCollatorWithPadding
from omegaconf import OmegaConf
from torch.amp import autocast
import torch.nn.functional as F
from lab_results.utils import mean_pooling, format_labs_to_strings

import logging
logging.getLogger("httpx").setLevel(logging.WARNING)

def prepare_text_for_bert(texts, tokenizer, collator, device = 'cuda'):
    # base tokenization with padding and subsequent flattening
    inputs_dict = tokenizer(texts, return_tensors="pt", padding=True).to(device)
    flattened_features = collator(
        [
            {"input_ids": i[a.bool()].tolist()}
            for i, a in zip(inputs_dict["input_ids"], inputs_dict["attention_mask"])
        ]
    )

    for k, v in flattened_features.items():
        if isinstance(v, torch.Tensor):
            flattened_features[k] = v.to(device)

    return flattened_features


class LabResultsEncoder(nn.Module):
    def __init__(self,cfg:OmegaConf):
        super().__init__()
        print('Lab Results Encoder')
        
        self.encoder_type = cfg.encoder_type
        if self.encoder_type == LabResultsEncoderType.BIO_LORD:
            self.tokenizer = AutoTokenizer.from_pretrained('FremyCompany/BioLORD-2023')
            self.model = AutoModel.from_pretrained('FremyCompany/BioLORD-2023')
            self.out_dim = 768
            self.num_of_states = 13
            
        elif self.encoder_type == LabResultsEncoderType.MODERN_BERT:
            model_id = "answerdotai/ModernBERT-base"
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
            self.model = AutoModelForMaskedLM.from_pretrained(
                model_id, device_map="cuda", dtype=torch.float32
            )
            self.out_dim = 768
            self.num_of_states = 23
            
        else:
            self.num_of_states = 1
            self.out_dim = 128
            
            if self.encoder_type == LabResultsEncoderType.FOURIER:
                self.model = FourierEmbedding(embed_dim=self.out_dim, n_frequencies=self.out_dim//2)
            elif self.encoder_type == LabResultsEncoderType.MLP:
                self.model = MLPEmbedding( embed_dim=self.out_dim)
            elif self.encoder_type == LabResultsEncoderType.PLE:
                self.model = PLEEmbedding( embed_dim=self.out_dim)
            elif self.encoder_type == LabResultsEncoderType.BIO_LORD_CLS:
                self.model = BioLordCls(embed_dim=self.out_dim)
            else:
                raise ValueError(f'Lab results encoder type {self.encoder_type} is not supported!')   

        if cfg.freeze:
            self.freeze()
    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False 
        print('Lab Results Encoder Frozen!')
        
    def unfreeze(self):
        for p in self.parameters():
            p.requires_grad = True 
        print('Lab Results Encoder Unrozen!')
        
    
    
    def forward_biolord(self, x, tokens_to_return :LabResultsTokensToReturn):
            x = format_labs_to_strings(x)
            encoded_input = self.tokenizer(x, padding=True, truncation=True, return_tensors='pt').to(self.model.device)
            out = self.model(**encoded_input)
            if tokens_to_return == LabResultsTokensToReturn.ALL_STATES:
                return torch.stack(out.hidden_states, dim=1)
            elif tokens_to_return == LabResultsTokensToReturn.LAST_STATE:
                return out.last_hidden_state
            elif tokens_to_return == LabResultsTokensToReturn.CLS:
                y = mean_pooling(out.last_hidden_state, encoded_input['attention_mask'])
                return F.normalize(y, p=2, dim=1)
            else:
                raise ValueError(f'{tokens_to_return} not supported!')
            
    def forward_modern_bert(self, x, tokens_to_return :LabResultsTokensToReturn):    
        x = format_labs_to_strings(x)
        inputs = prepare_text_for_bert(x, self.tokenizer, self.collator)
        out = self.model(**inputs, output_hidden_states=True)
        if tokens_to_return == LabResultsTokensToReturn.ALL_STATES:
            return torch.stack(out.hidden_states, dim=1)
        elif tokens_to_return == LabResultsTokensToReturn.LAST_STATE:
            return out.hidden_states[-1]
        elif tokens_to_return == LabResultsTokensToReturn.CLS:
            return out.hidden_states[-1].mean(1)
        else:
            raise ValueError(f'{tokens_to_return} not supported!')

    def forward(self, x, tokens_to_return :LabResultsTokensToReturn=LabResultsTokensToReturn.CLS):
        if self.encoder_type == LabResultsEncoderType.BIO_LORD:
            y = self.forward_biolord(x, tokens_to_return)
        elif self.encoder_type == LabResultsEncoderType.MODERN_BERT:
            y = self.forward_modern_bert(x, tokens_to_return)
        else:
            y = self.model(x)
        return y
    
   






if __name__ == '__main__':
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
        
        cfg = OmegaConf.create({"encoder_type": LabResultsEncoderType.FOURIER,
                                            'freeze':True})
        model = LabResultsEncoder(cfg)
        num_tests = 1
        x = {'test_idxs':torch.randint(low=0, high=50, size=(10, num_tests)),
            'values':torch.rand(10,num_tests)}
        y = model(x,  LabResultsTokensToReturn.ALL_STATES)
        print(y.shape)
        
