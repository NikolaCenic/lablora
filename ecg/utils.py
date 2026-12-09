
import numpy as np
import torch
from scipy import sparse
from scipy import signal
from functools import lru_cache

from scipy.sparse.linalg import spsolve
from scipy.signal import resample
from biosppy.signals.tools import filter_signal

def baseline_als(y, lam=1e8, p=1e-2, niter=10):
    """
    Asymmetric Least Squares Smoothing, i.e. asymmetric weighting of deviations to correct a baseline
    while retaining the signal peak information.
    Refernce: Paul H. C. Eilers and Hans F.M. Boelens, Baseline Correction with Asymmetric Least Squares Smoothing (2005).
    """
    L = len(y)
    D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2))
    D = lam * D.dot(D.transpose())
    w = np.ones(L)
    W = sparse.spdiags(w, 0, L, L)
    for i in range(niter):
        W.setdiag(w)
        Z = W + D
        z = spsolve(Z.tocsr(), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z

class ECGNormalisation(object):
    """
    Time series normalisation.
    """

    def __init__(self, mode="group_wise", groups=[3, 6, 12]) -> None:
        self.mode = mode
        self.groups = groups

    def __call__(self, sample) -> np.array:
        sample_dtype = sample.dtype

        if self.mode == "sample_wise":
            mean = np.mean(sample)
            var = np.var(sample)

        elif self.mode == "channel_wise":
            mean = np.mean(sample, axis=-1, keepdims=True)
            var = np.var(sample, axis=-1, keepdims=True)

        elif self.mode == "group_wise":
            mean = []
            var = []

            lower_bound = 0
            for idx in self.groups:
                mean_group = np.mean(
                    sample[lower_bound:idx], axis=(0, 1), keepdims=True
                )
                mean_group = np.repeat(
                    mean_group, repeats=int(idx - lower_bound), axis=0
                )
                var_group = np.var(sample[lower_bound:idx], axis=(0, 1), keepdims=True)
                var_group = np.repeat(var_group, repeats=int(idx - lower_bound), axis=0)
                lower_bound = idx

                mean.extend(mean_group)
                var.extend(var_group)

            mean = np.array(mean, dtype=sample_dtype)
            var = np.array(var, dtype=sample_dtype)

        normalised_sample = (sample - mean) / (var + 1.0e-12) ** 0.5

        return normalised_sample
def process_ecg(sample):
    # remove nan
    sample = np.nan_to_num(sample)

    # clamp
    sample_std = sample.std()
    sample = np.clip(sample, a_min=-4 * sample_std, a_max=4 * sample_std)

    # remove baseline wander
    baselines = np.zeros_like(sample)
    for lead in range(sample.shape[0]):
        baselines[lead] = baseline_als(sample[lead], lam=1e7, p=0.3, niter=5)
    sample = sample - baselines

    # normalise
    transform = ECGNormalisation(mode="group_wise", groups=[3, 6, 12])
    sample = transform(sample)
    return sample

class ECGTransform:

    @staticmethod
    def normalize_ecg(ecg):
        if isinstance(ecg, torch.Tensor):
            ecg = ecg.numpy()
        if len(ecg.shape) == 3 and ecg.shape[0] == 1:
            ecg = ecg[0]
        ecg = torch.tensor(process_ecg(ecg)).unsqueeze(0)
        return ecg

    def __call__(self, x):
        return self.normalize_ecg(x)
    
    
    

class ECGTransformHubert:
    def __init__(self, fs=500, band=(0.05, 47), target_seconds=5, target_fs=100,
                 flat_tol=1e-6):
        self.fs, self.band, self.target_seconds = fs, tuple(band), target_seconds
        self.target_fs, self.flat_tol = target_fs, flat_tol

    @staticmethod
    @lru_cache(maxsize=8)
    def _sos(fs, band):
        return signal.butter(4, band, btype="bandpass", fs=fs, output="sos")

    @staticmethod
    def _fill_nans(x):
        # x: (12, T) float64; interpolate NaN/inf gaps per lead, zero dead leads
        for i in range(x.shape[0]):
            bad = ~np.isfinite(x[i])
            if bad.all():
                x[i] = 0.0
            elif bad.any():
                idx = np.arange(x.shape[1])
                x[i, bad] = np.interp(idx[bad], idx[~bad], x[i, ~bad])
        return x

    def _scale(self, x):
        mn, mx = x.min(1, keepdims=True), x.max(1, keepdims=True)
        rng = mx - mn
        out = np.zeros_like(x)
        ok = rng[:, 0] > self.flat_tol          # flat leads stay 0
        out[ok] = 2 * (x[ok] - mn[ok]) / rng[ok] - 1
        return out

    def __call__(self, ecg, fs=None):
        fs = fs or self.fs
        if isinstance(ecg, torch.Tensor):
            ecg = ecg.numpy()
        ecg = ecg.squeeze(0)
        
        assert ecg.shape[0] == 12, f"expected (12, T), got {ecg.shape}"

        ecg = self._fill_nans(ecg)
        ecg = signal.sosfiltfilt(self._sos(fs, self.band), ecg, axis=-1)

        # resample to target_fs (47 Hz lowpass already done -> no aliasing)
        n = self.fs * self.target_seconds                     # 2500 samples
        resampling_step = self.fs//self.target_fs # resmaple from 500 to 100 values/s
        ecg = self._scale(ecg[:,  :n][:, ::resampling_step])          # scale the window itself
        return torch.from_numpy(ecg.reshape(-1)).float()  # (6000,)