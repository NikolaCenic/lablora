from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
import torch
import numpy as np

class AUC:
    @property
    def __name__(self):
        return 'AUC'
    def __call__(self, x, ind = None):
        probs = torch.sigmoid(x['logits']).detach().cpu().numpy()
        targets = x['targets'].detach().cpu().numpy()
        if ind is not None:
            probs = probs[:, ind]
            targets = targets[:, ind]
        
        try:
            return np.round(roc_auc_score(targets, probs), 3)
        except ValueError:
            return 0.5

class F1:
    @property
    def __name__(self):
        return 'F1'
    def __call__(self, x, ind = None):
        probs = torch.sigmoid(x['logits']).detach().cpu().numpy()
        targets = x['targets'].detach().cpu().numpy()
        if ind is not None:
            probs = probs[:, ind]
            targets = targets[:, ind]
        preds = (probs > 0.5).astype(int)
        return np.round(f1_score(targets, preds, zero_division=0), 3)

class Precision:
    @property
    def __name__(self):
        return 'Precision'
    def __call__(self, x, ind = None):
        probs = torch.sigmoid(x['logits']).detach().cpu().numpy()
        targets = x['targets'].detach().cpu().numpy()
        if ind is not None:
            probs = probs[:, ind]
            targets = targets[:, ind]
        preds = (probs > 0.5).astype(int)
        return np.round(precision_score(targets, preds, zero_division=0), 3)

class Recall:
    @property
    def __name__(self):
        return 'Recall'
    def __call__(self, x, ind = None):
        probs = torch.sigmoid(x['logits']).detach().cpu().numpy()
        targets = x['targets'].detach().cpu().numpy()
        if ind is not None:
            probs = probs[:, ind]
            targets = targets[:, ind]
        preds = (probs > 0.5).astype(int)
        return np.round(recall_score(targets, preds, zero_division=0), 3)

class Sensitivity:
    @property
    def __name__(self):
        return 'Sensitivity'
    def __call__(self, x, ind = None):
        probs = torch.sigmoid(x['logits']).detach().cpu().numpy()
        targets = x['targets'].detach().cpu().numpy()
        if ind is not None:
            probs = probs[:, ind]
            targets = targets[:, ind]
        preds = (probs > 0.5).astype(int)
        return np.round(recall_score(targets, preds, zero_division=0), 3)

class Specificity:
    @property
    def __name__(self):
        return 'Specificity'
    def __call__(self, x, ind = None):
        probs = torch.sigmoid(x['logits']).detach().cpu().numpy()
        targets = x['targets'].detach().cpu().numpy()
        if ind is not None:
            probs = probs[:, ind]
            targets = targets[:, ind]
        preds = (probs > 0.5).astype(int)
        tn = np.sum((targets == 0) & (preds == 0))
        fp = np.sum((targets == 0) & (preds == 1))
        return np.round(tn / (tn + fp), 3) if (tn + fp) > 0 else 0.0

METRICS = [AUC(), F1(), Precision(), Recall(), Sensitivity(), Specificity()]
