from math import gcd

import numpy as np
import scipy.ndimage
import scipy.signal


def fill_nan_linear(x: np.ndarray) -> np.ndarray:
    """Fill NaN samples per lead by linear interpolation between neighbours.

    Interior NaNs are replaced by linear interpolation between the two
    nearest valid samples.  Leading / trailing NaNs are forward- /
    backward-filled with the nearest valid value.  Leads that are entirely
    NaN are zeroed.

    Should be called before resampling so NaNs do not propagate through the
    FIR filter.

    Parameters
    ----------
    x : np.ndarray
        Shape (num_leads, T).

    Returns
    -------
    np.ndarray
        Same shape and dtype, NaN-free.
    """
    out = x.copy()
    t = np.arange(x.shape[-1])
    for i in range(len(out)):
        lead = out[i]
        nan_mask = np.isnan(lead)
        if not nan_mask.any():
            continue
        valid = ~nan_mask
        if not valid.any():
            out[i] = 0.0
            continue
        out[i] = np.interp(t, t[valid], lead[valid])
    return out


def resample_ecg(
    x: np.ndarray,
    sampling_rate: float,
    output_sampling_rate: float = 500.0,
) -> np.ndarray:
    """Resample an ECG array from sampling_rate to output_sampling_rate.

    Uses polyphase FIR resampling (scipy.signal.resample_poly) with the
    up/down ratio reduced by their GCD.  The FIR filter is linear-phase
    (zero waveform distortion) and handles anti-aliasing in both directions.
    Edge transients are suppressed with linear signal extension.

    Parameters
    ----------
    x : np.ndarray of shape (num_leads, num_samples)
    sampling_rate : float
        Original sampling rate in Hz.
    output_sampling_rate : float
        Desired sampling rate in Hz (default 500 Hz).

    Returns
    -------
    np.ndarray of shape (num_leads, new_num_samples)
    """
    if sampling_rate == output_sampling_rate:
        return x
    g = gcd(int(output_sampling_rate), int(sampling_rate))
    up = int(output_sampling_rate) // g
    down = int(sampling_rate) // g
    return scipy.signal.resample_poly(x, up, down, axis=1, padtype="line").astype(
        x.dtype
    )


def remove_baseline_wander(
    x: np.ndarray,
    sampling_rate: float = 500.0,
) -> np.ndarray:
    """Remove baseline wander with a two-pass median filter.

    Parameters
    ----------
    x : np.ndarray of shape (num_leads, num_samples)
    sampling_rate : float
        Sampling rate of the signal in Hz.

    Returns
    -------
    np.ndarray of shape (num_leads, num_samples)
    """
    w1 = int(0.2 * sampling_rate) | 1
    w2 = int(0.6 * sampling_rate) | 1
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        baseline = scipy.ndimage.median_filter(x[i], size=w1, mode="nearest")
        baseline = scipy.ndimage.median_filter(baseline, size=w2, mode="nearest")
        out[i] = x[i] - baseline
    return out.astype(x.dtype)


def preprocess_ecg(
    x: np.ndarray,
    sampling_rate: float,
    output_sampling_rate: float = 500.0,
    target_length: int = 5000,
    remove_baseline: bool = True,
    mv_per_unit: float = 1.0,
) -> np.ndarray:
    """Full preprocessing pipeline for a single ECG.

    1. Convert raw ADC units to millivolts.
    2. Resample to output_sampling_rate.
    3. Optionally remove baseline wander.
    4. Crop or zero-pad to target_length samples.

    Parameters
    ----------
    x : np.ndarray of shape (num_leads, num_samples)
    sampling_rate : float
        Input sampling rate in Hz.
    output_sampling_rate : float
        Target sampling rate (default 500 Hz).
    target_length : int
        Target number of samples per lead (default 5000 = 10 s at 500 Hz).
    remove_baseline : bool
        Apply baseline wander removal (default True).
    mv_per_unit : float
        Conversion factor from raw units to millivolts (default 1.0).

    Returns
    -------
    np.ndarray of shape (num_leads, target_length), dtype float32
    """
    x = x.astype(np.float32) * mv_per_unit
    x = resample_ecg(x, sampling_rate, output_sampling_rate)
    if remove_baseline:
        x = remove_baseline_wander(x, sampling_rate=output_sampling_rate)

    T = x.shape[1]
    if T >= target_length:
        start = (T - target_length) // 2
        x = x[:, start : start + target_length]
    else:
        pad = target_length - T
        x = np.pad(x, ((0, 0), (0, pad)), mode="constant")
    return x.astype(np.float32)
