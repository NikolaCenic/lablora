"""
Encoding a single continuous lab value (troponin, range ~0-5 ng/mL,
majority mass in 0.003-1.553) into a d-dimensional vector.

Three approaches implemented, all sharing the same interface:
given a batch of raw troponin values x (shape [B], NaN = missing),
return a [B, d] tensor.

  1. PLEEmbedding      - Piecewise Linear Encoding (Gorishniy et al. 2022)
  2. MLPEmbedding       - learned scalar -> MLP -> vector
  3. FourierEmbedding   - sinusoidal / NeRF-style positional features

Notes specific to troponin:
  - Distribution is heavily right-skewed (majority 0.003-1.553, long tail to 5).
  - Clinically meaningful thresholds exist (e.g., ~0.04 ng/mL as a common
    99th-percentile URL cutoff, ~0.4 ng/mL often used as a "clearly positive"
    rule-in threshold in some assays). These are illustrative -- use your
    institution's assay-specific cutoffs.
  - All three implementations log1p-transform the raw value before further
    processing (except PLE, which instead places bin edges densely in the
    low range) since a linear scale wastes resolution on the skew.
  - All three handle missingness with a dedicated learned "missing" vector
    rather than silently imputing zero/mean.
"""
import json
import os
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from lab_results.utils import mean_pooling, format_labs_to_strings
from lab_results.constants import MASK_LAB_TEST_INDEX
import torch.nn.functional as F

from lab_results.constants import TROPONIN_BINS, TROPONIN_LOG1P_MEAN, TROPONIN_LOG1P_STD
def ple_encode(x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """
    For value x in bin i (edges[i] <= x < edges[i+1]):
      - bins < i  -> 1.0
      - bin i     -> fractional position (x - edges[i]) / (edges[i+1] - edges[i])
      - bins > i  -> 0.0
    Returns [B, n_bins] where n_bins = len(edges) - 1.
    """
    x_clipped = torch.clamp(x, edges[0], edges[-1]).unsqueeze(-1)      # [B, 1]
    lo = edges[:-1].unsqueeze(0)                                       # [1, n_bins]
    hi = edges[1:].unsqueeze(0)                                        # [1, n_bins]
    frac = (x_clipped - lo) / (hi - lo)
    return torch.clamp(frac, 0.0, 1.0)

class SingleLabEncoderShared(nn.Module):
    def __init__(self, lab_test_embedding_dim):
        super().__init__()
        with open(os.path.join(os.path.dirname(__file__), 'lab_test_mapping.json'), 'r') as f:
            self.lab_test_mapping = json.load(f)
        self.lab_test_embedding = nn.Embedding(len(self.lab_test_mapping), lab_test_embedding_dim, padding_idx= MASK_LAB_TEST_INDEX)
    def add_lab_test_embeddings(self, out, x):
        test_idx = x['test_idxs'].to(self.lab_test_embedding.weight.device)
        return out + self.lab_test_embedding(test_idx)
    
class PLEEmbedding(SingleLabEncoderShared):
    def __init__(self,  embed_dim: int = 16):
        
        super().__init__(lab_test_embedding_dim=embed_dim)
        self.n_bins = TROPONIN_BINS.shape[0] - 1
        self.register_buffer("edges",TROPONIN_BINS)
        self.proj = nn.Linear(self.n_bins,embed_dim)
            
        
        
    def forward(self, x: dict) -> torch.Tensor:
        enc = ple_encode(x['values'], self.edges)
        enc = self.proj(enc)
        enc =self.add_lab_test_embeddings(enc, x)
        
        return enc


# ---------------------------------------------------------------------------
# 2. Learned MLP projection
# ---------------------------------------------------------------------------

class MLPEmbedding(SingleLabEncoderShared):
    """
    scalar -> log1p -> standardize -> small MLP -> d-dim vector.
    mean/std should be fit on log1p(train_values); defaults below are
    rough placeholders for the 0.003-1.553 dense troponin range.
    """
    def __init__(self,embed_dim: int = 16, hidden_dim: int = None):
        
        super().__init__(lab_test_embedding_dim=embed_dim)
        if hidden_dim is None:
            hidden_dim = embed_dim//2
            
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        
        

    def forward(self, x: dict) -> torch.Tensor:
        lab_test_values = x['values']
        z = ( torch.log1p(lab_test_values) - TROPONIN_LOG1P_MEAN) / TROPONIN_LOG1P_STD
        out = self.net(z.unsqueeze(-1))
        out = self.add_lab_test_embeddings(out, x)
        
        
        return out


# ---------------------------------------------------------------------------
# 3. Sinusoidal / Fourier features
# ---------------------------------------------------------------------------

class FourierEmbedding(SingleLabEncoderShared):
    """
    scalar -> log1p -> [sin, cos] at log-spaced frequencies -> optional
    linear projection to embed_dim. Log-spaced frequencies give resolution
    at both the dense low range and the sparse tail.
    """
    def __init__(self, embed_dim: int = 16, n_frequencies: int = 64,
                 min_freq: float = 1.0, max_freq: float = 100.0):
        super().__init__(lab_test_embedding_dim=embed_dim)
        freqs = torch.logspace(np.log10(min_freq), np.log10(max_freq), n_frequencies)
        self.register_buffer("freqs", freqs)
            
    def forward(self, x: dict) -> torch.Tensor:
        lab_test_values = x['values']
        z = torch.log1p(lab_test_values).unsqueeze(-1) * self.freqs.unsqueeze(0)  # [B, n_freq]
        feats = torch.cat([torch.sin(z), torch.cos(z)], dim=-1)                  # [B, 2*n_freq]
                
        feats = self.add_lab_test_embeddings(feats, x)
        return feats

class BioLordCls(nn.Module):
    def __init__(self,embed_dim: int = 128):
        super().__init__()
        
        self.tokenizer = AutoTokenizer.from_pretrained('FremyCompany/BioLORD-2023')
        self.model = AutoModel.from_pretrained('FremyCompany/BioLORD-2023')
        self.freeze_encoder()
        
    def freeze_encoder(self):
        for p in self.model.parameters():
            p.requires_grad = False 
        print('BioLord Encoder Frozen!')
    def forward(self, x):
        x = format_labs_to_strings(x)
        encoded_input = self.tokenizer(x, padding=True, truncation=True, return_tensors='pt').to(self.model.device)
        out = self.model(**encoded_input)
        print(out.last_hidden_state.shape)
        y = mean_pooling(out.last_hidden_state, encoded_input['attention_mask'])
        print(y.shape)
        
        feats =  F.normalize(y, p=2, dim=1).unsqueeze(1)

        
        return feats
        
# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    #m = BioLordCls()
    x = {'test_idxs':torch.randint(low=0, high=50, size=(16, 1)), 'values':torch.rand(16,1)}
    x['values'][0] = 0
    #y = m(x)
    #print(y.shape)
    #exit()
    m = FourierEmbedding()
    y= m(x)
    print(y)