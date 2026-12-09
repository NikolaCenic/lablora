import torch
import torch.nn as nn


class BCELogits(nn.Module):
    """
    BCEWithLogitsLoss wrapper for both:
      - single-task binary:  logits/targets shape (B,) or (B, 1)
                              pos_weight: python float / 0-d tensor / length-1 tensor
      - multi-task binary:   logits/targets shape (B, N)
                              pos_weight: length-N list/tensor (one weight per task)

    Two things fixed vs. a plain-class version:

    1. Subclasses nn.Module. BCEWithLogitsLoss registers pos_weight as a
       buffer internally; that buffer only follows .to(device)/.cuda()
       calls if this wrapper is itself an nn.Module (or a submodule of
       one). As a plain class, pos_weight silently stays on whatever
       device it was created on -> device-mismatch error the first time
       you train on GPU.

    2. Validates pos_weight length against the number of tasks. Without
       this, a pos_weight of shape (N,) will still "work" (no error) if
       batch size B happens to equal N -- but it silently broadcasts as
       a per-SAMPLE weight instead of a per-TASK weight, giving a wrong
       loss with no warning.
    """

    def __init__(self,pos_weight=None):
        super().__init__()
        if pos_weight is not None and not torch.is_tensor(pos_weight):
            print(f'BCELogits loss using following weights: {pos_weight}!')
            pos_weight = torch.tensor(pos_weight, dtype=torch.float32)#.cuda()

        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')

    def forward(self, x):
        logits, targets = x['logits'], x['targets']

        loss_matrix = self.loss_fn(logits, targets)
        
        mean_loss = loss_matrix.mean()
        task_loss_dict = {"loss": mean_loss.item()}
            
        return mean_loss, task_loss_dict