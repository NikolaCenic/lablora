"""
Handcrafted ECG features for stenosis classification (e.g. with XGBoost).

Extracts the clinically most relevant features for coronary artery disease from a
raw 10-second 12-lead ECG. Fiducial points (wave onsets, peaks, offsets) are detected
once on lead II and reused for all leads, since all 12 leads are recorded simultaneously.
All per-beat values are aggregated with the median over the beats of the recording.

FEATURES (with relevance for stenosis)
---------------------------------------------------------------------------------------
Per lead (12 leads x 5 = 60 features), named "<lead>_<feature>":

  st_j      ST-segment level at the J-point (end of QRS), relative to the baseline
            at QRS onset. HIGH: ST depression/elevation is the classic sign of
            myocardial ischemia.
  st_j60    ST-segment level 60 ms after the J-point. HIGH: the standard
            measurement point for ischemic ST changes, less affected by the end
            of the QRS complex than st_j.
  t_amp     T-wave amplitude (negative = inverted T wave). HIGH: T-wave inversion
            or flattening indicates ischemia or a previous infarction.
  q_amp     Q-wave amplitude (more negative = deeper Q wave). HIGH: pathological
            Q waves are the classic sign of a previous myocardial infarction.
  r_amp     R-wave amplitude. MEDIUM: low R waves in V1-V4 ("poor R-wave
            progression") can indicate a previous anterior infarction; also used
            for the axes and the Sokolow-Lyon index.

Global (8 features):

  qrs_ms         QRS duration (ms). MEDIUM: prolonged QRS (bundle branch blocks,
                 conduction disease) is associated with coronary disease.
  qtc_ms         Heart-rate-corrected QT interval (Bazett, ms). MEDIUM: QTc
                 prolongation is linked to ischemia and cardiovascular risk.
  hr_bpm         Heart rate (beats/min). LOW-MEDIUM: general cardiovascular risk
                 factor, not specific to stenosis.
  sokolow_lyon   S(V1) + max(R(V5), R(V6)). MEDIUM: marker of left ventricular
                 hypertrophy, often caused by hypertension.
  qrs_axis       Frontal QRS axis (degrees, from leads I and aVF). LOW-MEDIUM.
  t_axis         Frontal T axis (degrees). LOW-MEDIUM.
  qrs_t_angle    Absolute angle between QRS and T axes (0-180 degrees). MEDIUM-HIGH:
                 a wide angle is an established marker of abnormal repolarization
                 and cardiovascular risk.
  n_beats        Number of detected beats; useful as a signal-quality indicator.

Failed detections yield NaN, which XGBoost handles natively.
Amplitudes are in the units of the input signal (usually mV).
"""

import warnings

import numpy as np
import pandas as pd
import neurokit2 as nk

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
REF_LEAD = "II"
FEATURE_NAMES = (
    [f"{l}_{f}" for l in LEADS for f in ["st_j", "st_j60", "t_amp", "q_amp", "r_amp"]]
    + ["qrs_ms", "qtc_ms", "hr_bpm", "sokolow_lyon", "qrs_axis", "t_axis",
       "qrs_t_angle", "n_beats"]
)

# Physiologically plausible ranges; values outside are treated as failed detections.
VALID_RANGES = {"qrs_ms": (40, 220), "qtc_ms": (250, 650), "hr_bpm": (25, 220)}


def _median(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanmedian(x)) if np.any(~np.isnan(x)) else np.nan


def _values_at(sig, idx):
    """Signal values at sample indices that may contain NaN or fall out of range."""
    idx = np.asarray(idx, dtype=float)
    out = np.full(len(idx), np.nan)
    ok = ~np.isnan(idx) & (idx >= 0) & (idx < len(sig))
    out[ok] = sig[idx[ok].astype(int)]
    return out


def _axis(lead_i, lead_avf):
    return float(np.degrees(np.arctan2(lead_avf, lead_i)))


def ecg_features(ecg, fs=500):
    """Extract features from one ECG.

    Args:
        ecg: array of shape (12, n_samples), leads in the order of LEADS.
        fs: sampling rate in Hz.
    Returns:
        dict mapping feature name to value (NaN where extraction failed).
    """
    feats = {name: np.nan for name in FEATURE_NAMES}
    ecg = np.asarray(ecg, dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ref = nk.ecg_clean(ecg[LEADS.index(REF_LEAD)], sampling_rate=fs)
            _, info = nk.ecg_peaks(ref, sampling_rate=fs)
            r_peaks = np.asarray(info["ECG_R_Peaks"])
            if len(r_peaks) < 3:
                return feats
            _, waves = nk.ecg_delineate(ref, info, sampling_rate=fs, method="dwt")
        except Exception:
            return feats

    w = {k: np.asarray(v, dtype=float) for k, v in waves.items()}
    qrs_on, qrs_off, t_off = w["ECG_R_Onsets"], w["ECG_R_Offsets"], w["ECG_T_Offsets"]

    # ---- Global timing features (lead II) ----
    rr = np.diff(r_peaks) / fs
    feats["n_beats"] = len(r_peaks)
    feats["hr_bpm"] = 60.0 / np.mean(rr)
    feats["qrs_ms"] = _median((qrs_off - qrs_on) / fs * 1000)
    qt_ms = _median((t_off - qrs_on) / fs * 1000)
    feats["qtc_ms"] = qt_ms / np.sqrt(np.median(rr))
    for name, (lo, hi) in VALID_RANGES.items():
        if not (lo <= feats[name] <= hi):
            feats[name] = np.nan

    # ---- Per-lead amplitude and ST features ----
    j60 = qrs_off + 0.06 * fs
    for i, lead in enumerate(LEADS):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sig = nk.ecg_clean(ecg[i], sampling_rate=fs)
        baseline = _median(_values_at(sig, qrs_on))  # isoelectric level at QRS onset
        feats[f"{lead}_st_j"] = _median(_values_at(sig, qrs_off)) - baseline
        feats[f"{lead}_st_j60"] = _median(_values_at(sig, j60)) - baseline
        feats[f"{lead}_t_amp"] = _median(_values_at(sig, w["ECG_T_Peaks"])) - baseline
        feats[f"{lead}_q_amp"] = _median(_values_at(sig, w["ECG_Q_Peaks"])) - baseline
        feats[f"{lead}_r_amp"] = _median(_values_at(sig, r_peaks)) - baseline

    # ---- Derived features ----
    # S-wave depth in V1 for the Sokolow-Lyon index.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v1 = nk.ecg_clean(ecg[LEADS.index("V1")], sampling_rate=fs)
    s_v1 = abs(_median(_values_at(v1, w["ECG_S_Peaks"])) - _median(_values_at(v1, qrs_on)))
    feats["sokolow_lyon"] = s_v1 + np.nanmax([feats["V5_r_amp"], feats["V6_r_amp"]])

    # Net QRS deflection approximated by R + Q amplitude (Q is negative).
    net_qrs = lambda l: np.nansum([feats[f"{l}_r_amp"], feats[f"{l}_q_amp"]])
    feats["qrs_axis"] = _axis(net_qrs("I"), net_qrs("aVF"))
    feats["t_axis"] = _axis(feats["I_t_amp"], feats["aVF_t_amp"])
    angle = abs(feats["qrs_axis"] - feats["t_axis"]) % 360
    feats["qrs_t_angle"] = 360 - angle if angle > 180 else angle
    return feats


def extract_dataset(ecgs, fs=500):
    """Extract features for many ECGs.

    Args:
        ecgs: iterable of arrays of shape (12, n_samples).
    Returns:
        pandas DataFrame with one row per ECG and one column per feature.
    """
    return pd.DataFrame([ecg_features(x, fs) for x in ecgs], columns=FEATURE_NAMES)


if __name__ == "__main__":
    # Smoke test on a simulated ECG (12 scaled copies of one simulated lead).
    sim = nk.ecg_simulate(duration=10, sampling_rate=500, heart_rate=70, random_state=0)
    gains = np.array([1.0, 1.2, 0.4, -1.0, 0.5, 0.8, -0.5, 0.3, 0.9, 1.3, 1.2, 1.0])
    ecg = gains[:, None] * sim[None, :]
    df = extract_dataset([ecg])
    print(f"{df.shape[1]} features, {int(df.isna().sum(axis=1).iloc[0])} missing")
    print(df.iloc[0][["hr_bpm", "qrs_ms", "qtc_ms", "II_st_j60", "II_t_amp",
                      "qrs_axis", "qrs_t_angle", "sokolow_lyon"]].round(3))