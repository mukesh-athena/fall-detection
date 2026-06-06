"""
feature_extractor.py
====================
Converts each (window_samples, 14) window into a flat 128-feature vector.

Feature categories
------------------
  1. Time-domain stats     — 7 stats × 14 channels          =  98 features
  2. Frequency-domain      — 4 features × 4 acc channels    =  16 features
  3. Cross-axis & magnitude— SMA, correlations, tilt        =   8 features
  4. Gait / step features  — cadence, regularity, autocorr  =   6 features
                                                    TOTAL   = 128 features

Channel order in each window (matches SIGNAL_COLS in data_loader.py)
---------------------------------------------------------------------
  0: a_x       1: a_y       2: a_z
  3: g_x       4: g_y       5: g_z
  6: acc_tot
  7: a_x jerk  8: a_y jerk  9: a_z jerk
  10: g_x jerk 11: g_y jerk 12: g_z jerk
  13: acc_tot jerk

Usage
-----
    from data_loader import load_dataset
    from feature_extractor import extract_all

    dataset = load_dataset()
    X_feat  = extract_all(dataset.X)   # (n_windows, 128)
    y       = dataset.y                # (n_windows,)
    groups  = dataset.groups           # (n_windows,) for LOSO
"""

import numpy as np
from scipy.signal import find_peaks
from scipy.stats  import skew, kurtosis


# ─────────────────────────── CHANNEL INDICES ────────────────────────────────

ACC_AXES   = [0, 1, 2]       # a_x, a_y, a_z
GYRO_AXES  = [3, 4, 5]       # g_x, g_y, g_z
ACC_TOT    = 6               # acc_tot
ALL_CHANS  = list(range(14)) # all 14 channels for time-domain stats
FFT_CHANS  = [0, 1, 2, 6]   # acc axes + acc_tot for frequency features

# Gait frequency band (Hz) — normal walking cadence is ~1–3 Hz
GAIT_BAND_LOW  = 0.5
GAIT_BAND_HIGH = 3.0

# ────────────────────────────────────────────────────────────────────────────


# ─────────────────────── 1. TIME-DOMAIN STATS (98) ──────────────────────────
# 7 statistics × 14 channels = 98 features

def _time_domain(window: np.ndarray) -> np.ndarray:
    """
    Compute 7 statistics for every channel in the window.
    window: (samples, 14)
    returns: (98,)
    """
    feats = []
    for ch in ALL_CHANS:
        sig = window[:, ch]
        feats.append(float(np.mean(sig)))
        feats.append(float(np.std(sig)))
        feats.append(float(np.sqrt(np.mean(sig ** 2))))           # RMS
        feats.append(float(np.max(sig) - np.min(sig)))            # range
        feats.append(float(skew(sig)))
        feats.append(float(kurtosis(sig)))
        # Zero-crossing rate — fraction of samples where sign changes
        zcr = np.sum(np.diff(np.sign(sig)) != 0) / max(len(sig) - 1, 1)
        feats.append(float(zcr))
    return np.array(feats, dtype=np.float32)   # (98,)


# ─────────────────── 2. FREQUENCY-DOMAIN FEATURES (16) ─────────────────────
# 4 features × 4 channels (a_x, a_y, a_z, acc_tot) = 16 features

def _freq_domain(window: np.ndarray, hz: float) -> np.ndarray:
    """
    Compute dominant frequency, its power, spectral energy ratio in the
    gait band, and spectral centroid for each of the 4 acc channels.
    window : (samples, 14)
    hz     : sampling rate
    returns: (16,)
    """
    n     = window.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / hz)   # frequency axis

    # Gait band mask
    band_mask = (freqs >= GAIT_BAND_LOW) & (freqs <= GAIT_BAND_HIGH)

    feats = []
    for ch in FFT_CHANS:
        sig      = window[:, ch]
        spectrum = np.abs(np.fft.rfft(sig)) ** 2   # power spectrum

        total_power = spectrum.sum()
        if total_power == 0:
            feats.extend([0.0, 0.0, 0.0, 0.0])
            continue

        # Dominant frequency — index of highest power bin
        dom_idx   = int(np.argmax(spectrum))
        dom_freq  = float(freqs[dom_idx])
        dom_power = float(spectrum[dom_idx])

        # Spectral energy ratio — fraction of power in the gait band
        band_ratio = float(spectrum[band_mask].sum() / total_power)

        # Spectral centroid — weighted mean frequency
        centroid = float(np.sum(freqs * spectrum) / total_power)

        feats.extend([dom_freq, dom_power, band_ratio, centroid])

    return np.array(feats, dtype=np.float32)   # (16,)


# ──────────────── 3. CROSS-AXIS & MAGNITUDE FEATURES (8) ───────────────────

def _cross_axis(window: np.ndarray) -> np.ndarray:
    """
    Signal Magnitude Area, axis correlations, and trunk tilt estimate.
    window : (samples, 14)
    returns: (8,)
    """
    ax, ay, az = window[:, 0], window[:, 1], window[:, 2]
    gx, gy, gz = window[:, 3], window[:, 4], window[:, 5]

    # Signal Magnitude Area — mean absolute value summed across axes
    sma_acc  = float(np.mean(np.abs(ax)) + np.mean(np.abs(ay)) + np.mean(np.abs(az)))
    sma_gyro = float(np.mean(np.abs(gx)) + np.mean(np.abs(gy)) + np.mean(np.abs(gz)))

    # Pairwise Pearson correlations between accelerometer axes
    def _corr(a, b):
        if np.std(a) == 0 or np.std(b) == 0:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    corr_xy = _corr(ax, ay)
    corr_xz = _corr(ax, az)
    corr_yz = _corr(ay, az)

    # Correlation between acc magnitude and gyro magnitude
    acc_mag  = window[:, ACC_TOT]
    gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)
    corr_ag  = _corr(acc_mag, gyro_mag)

    # Mean trunk tilt angle estimate from acc axes (degrees)
    # atan2(az, sqrt(ax^2 + ay^2)) — angle from horizontal plane
    tilt = np.degrees(np.arctan2(np.mean(az), np.sqrt(np.mean(ax)**2 + np.mean(ay)**2)))
    tilt = float(tilt)

    # Tilt variability (std of per-sample tilt)
    per_sample_tilt = np.degrees(np.arctan2(az, np.sqrt(ax**2 + ay**2 + 1e-8)))
    tilt_std = float(np.std(per_sample_tilt))

    return np.array(
        [sma_acc, sma_gyro, corr_xy, corr_xz, corr_yz, corr_ag, tilt, tilt_std],
        dtype=np.float32
    )   # (8,)


# ──────────────────── 4. GAIT / STEP FEATURES (6) ──────────────────────────

def _gait_features(window: np.ndarray, hz: float) -> np.ndarray:
    """
    Step detection on acc_tot, cadence, step interval stats, and
    autocorrelation-based periodicity measure.
    window : (samples, 14)
    hz     : sampling rate
    returns: (6,)
    """
    acc_mag = window[:, ACC_TOT]
    n       = len(acc_mag)

    # Step detection via peaks in acc_tot
    # min_distance = ~0.3 s (fast walking lower bound at 6 Hz ≈ 2 samples)
    min_dist = max(2, int(hz * 0.3))
    peaks, _ = find_peaks(
        acc_mag,
        height   = float(np.mean(acc_mag)),   # above-mean threshold
        distance = min_dist,
    )

    step_count = len(peaks)

    if step_count >= 2:
        intervals    = np.diff(peaks) / hz          # step intervals in seconds
        interval_mean = float(np.mean(intervals))
        interval_std  = float(np.std(intervals))
        # Coefficient of variation — normalised variability (key fall-risk feature)
        cv = interval_std / interval_mean if interval_mean > 0 else 0.0
        cadence = float(step_count / (n / hz) * 60)  # steps per minute
    else:
        # Not enough peaks — fill with neutral values
        interval_mean = 0.0
        interval_std  = 0.0
        cv            = 0.0
        cadence       = 0.0

    # Autocorrelation periodicity — strength of the dominant periodic component
    # Computed on acc_tot; high value = regular, rhythmic gait
    if n > 4:
        ac        = np.correlate(acc_mag - acc_mag.mean(), acc_mag - acc_mag.mean(), mode="full")
        ac        = ac[n - 1:]           # keep non-negative lags only
        ac        = ac / (ac[0] + 1e-8)  # normalise to 1 at lag 0
        # Peak of autocorrelation at lag > 0 indicates step periodicity
        ac_peaks, _ = find_peaks(ac[1:], height=0)
        autocorr_peak = float(ac[ac_peaks[0] + 1]) if len(ac_peaks) > 0 else 0.0
    else:
        autocorr_peak = 0.0

    return np.array(
        [step_count, cadence, interval_mean, interval_std, cv, autocorr_peak],
        dtype=np.float32
    )   # (6,)


# ─────────────────────────── PUBLIC API ─────────────────────────────────────

def extract_window(window: np.ndarray, hz: float = 6.03) -> np.ndarray:
    """
    Extract all 128 features from a single window.

    Parameters
    ----------
    window : np.ndarray, shape (window_samples, 14)
    hz     : sampling rate used during windowing (from dataset)

    Returns
    -------
    np.ndarray, shape (128,)
    """
    td   = _time_domain(window)          #  98
    fd   = _freq_domain(window, hz)      #  16
    ca   = _cross_axis(window)           #   8
    gait = _gait_features(window, hz)    #   6
    vec  = np.concatenate([td, fd, ca, gait])
    assert len(vec) == 128, f"Feature count mismatch: {len(vec)}"
    return vec.astype(np.float32)


def extract_all(
    X: np.ndarray,
    hz: float = 6.03,
    verbose: bool = True,
) -> np.ndarray:
    """
    Extract features from every window in the dataset.

    Parameters
    ----------
    X       : np.ndarray, shape (n_windows, window_samples, 14)
              This is dataset.X from the data loader.
    hz      : sampling rate (use dataset.records[0].sampling_rate_hz)
    verbose : print progress every 50 windows

    Returns
    -------
    np.ndarray, shape (n_windows, 128)   dtype: float32
    """
    n_windows = X.shape[0]
    out       = np.zeros((n_windows, 128), dtype=np.float32)

    for i in range(n_windows):
        out[i] = extract_window(X[i], hz)
        if verbose and (i + 1) % 50 == 0:
            print(f"  Extracted features for {i + 1}/{n_windows} windows...")

    if verbose:
        print(f"  Done. Feature matrix shape: {out.shape}")

    return out


def feature_names() -> list[str]:
    """
    Return the list of 128 feature names in extraction order.
    Useful for feature importance plots after training.
    """
    stat_names = ["mean", "std", "rms", "range", "skew", "kurt", "zcr"]
    chan_names  = [
        "a_x", "a_y", "a_z",
        "g_x", "g_y", "g_z",
        "acc_tot",
        "a_x_jerk", "a_y_jerk", "a_z_jerk",
        "g_x_jerk", "g_y_jerk", "g_z_jerk",
        "acc_tot_jerk",
    ]
    fft_chan_names = ["a_x", "a_y", "a_z", "acc_tot"]
    fft_stat_names = ["dom_freq", "dom_power", "band_ratio", "centroid"]

    names = []

    # Time-domain: stat_channel
    for ch in chan_names:
        for st in stat_names:
            names.append(f"{st}_{ch}")

    # Frequency-domain: fft_stat_channel
    for ch in fft_chan_names:
        for st in fft_stat_names:
            names.append(f"fft_{st}_{ch}")

    # Cross-axis
    names += [
        "sma_acc", "sma_gyro",
        "corr_ax_ay", "corr_ax_az", "corr_ay_az",
        "corr_acc_gyro",
        "tilt_mean", "tilt_std",
    ]

    # Gait
    names += [
        "step_count", "cadence",
        "step_interval_mean", "step_interval_std",
        "step_interval_cv", "autocorr_peak",
    ]

    assert len(names) == 128, f"Name count mismatch: {len(names)}"
    return names


# ─────────────────────────── ENTRY POINT ────────────────────────────────────

if __name__ == "__main__":
    from data_loader import load_dataset

    print("Loading dataset...")
    dataset = load_dataset(verbose=False)
    hz      = dataset.records[0].sampling_rate_hz

    print(f"\nExtracting features (hz={hz:.2f})...")
    X_feat  = extract_all(dataset.X, hz=hz)
    y       = dataset.y
    groups  = dataset.groups

    print(f"\nFeature matrix : {X_feat.shape}  (windows × features)")
    print(f"Labels         : {y.shape}   unique={set(y)}")
    print(f"Groups         : {groups.shape}  unique participants={len(set(groups))}")

    # Sanity check — no NaNs or Infs
    nan_count = int(np.isnan(X_feat).sum())
    inf_count = int(np.isinf(X_feat).sum())
    print(f"\nNaN values  : {nan_count}  {'OK' if nan_count == 0 else 'WARNING — check signal quality'}")
    print(f"Inf values  : {inf_count}  {'OK' if inf_count == 0 else 'WARNING — check signal quality'}")

    # Feature value ranges — useful sanity check before training
    print("\nPer-feature stats (first 10 features):")
    names = feature_names()
    print(f"  {'Feature':<30}  {'Mean':>8}  {'Std':>8}  {'Min':>8}  {'Max':>8}")
    print(f"  {'─'*30}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*8}")
    for i in range(10):
        col = X_feat[:, i]
        print(
            f"  {names[i]:<30}  "
            f"{col.mean():>8.3f}  "
            f"{col.std():>8.3f}  "
            f"{col.min():>8.3f}  "
            f"{col.max():>8.3f}"
        )

    # Save for use in train.py
    np.save("data/X_features.npy", X_feat)
    np.save("data/y_labels.npy",   y)
    np.save("data/groups.npy",     groups)
    print("\nSaved to data/X_features.npy, data/y_labels.npy, data/groups.npy")
    print("Ready for train.py")
