"""
data_loader.py
==============
Loads Walk CSV files from the nested Signal_Data folder structure,
reads participant labels from ParticipantsData.xlsx, and produces
windowed, labelled numpy arrays ready for feature extraction.

Expected project layout
-----------------------
project/
├── data/
│   ├── Signal_Data/
│   │   ├── ps01/
│   │   │   ├── Trial 0/
│   │   │   │   ├── Walk 1.csv
│   │   │   │   ├── Walk 2.csv
│   │   │   │   └── ...
│   │   │   ├── Trial 1/
│   │   │   └── Trial 2/
│   │   ├── ps02/
│   │   └── ... (ps01 to ps34)
│   └── Participants_Information/
│       └── ParticipantsData.xlsx
├── data_loader.py
├── feature_extractor.py
└── train.py

Quick start
-----------
    from data_loader import load_dataset

    dataset = load_dataset()
    print(dataset.summary())

    # Shapes ready for feature extraction:
    # dataset.X      → (total_windows, 30, 14)  float32
    # dataset.y      → (total_windows,)          int   (1=Risk, 0=Non-Risk)
    # dataset.groups → (total_windows,)          int   (participant index for LOSO)
"""

import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ─────────────────────────── CONFIG ────────────────────────────────────────

# ── UPDATE THESE PATHS TO MATCH YOUR FOLDER LOCATION ──────────────────────
DATA_DIR   = Path("data/Signal_Data")
LABEL_FILE = Path("data/Participants_Information/ParticipantsData.csv")
# ──────────────────────────────────────────────────────────────────────────

# Signal columns — exactly as they appear in the CSVs
SIGNAL_COLS = [
    "a_x", "a_y", "a_z",           # accelerometer axes
    "g_x", "g_y", "g_z",           # gyroscope axes
    "acc_tot",                       # acceleration magnitude
    "a_x jerk", "a_y jerk", "a_z jerk",
    "g_x jerk", "g_y jerk", "g_z jerk",
    "acc_tot jerk",                  # 14 channels total
]

# Metadata columns in the CSV files
SUBJECT_COL  = "Subject"
TRIAL_COL    = "Trial Num"
DURATION_COL = "Duration"
TYPE_COL     = "Type"           # activity type column: "Walk", "Turn", "Sit"
WALK_TYPES   = {"Walk"}         # keep only Walk rows

# Participant info / label columns
LABEL_ID_COL = "ID"             # participant ID column in Excel file
LABEL_COL    = "TUG_Risk"       # label column: "Risk" or "Non-Risk"
LABEL_MAP    = {"Risk": 1, "Non-Risk": 0}

# Which CSV files inside each Trial folder to load
# Walk 1 and Walk 2 are pure walk recordings — we use both
WALK_FILE_NAMES = {"Walk 1", "Walk 2"}

# Windowing
# At ~6 Hz: 5 s × 6 Hz = 30 samples per window, step = 15 samples (50% overlap)
WINDOW_SEC = 5.0
OVERLAP    = 0.5

# ────────────────────────────────────────────────────────────────────────────


# ─────────────────────────── DATA STRUCTURES ────────────────────────────────

@dataclass
class TrialRecord:
    """One Walk CSV file = one walking segment for one participant."""
    participant_id:   str
    trial_num:        int
    walk_num:         int           # 1 or 2 (Walk 1 or Walk 2)
    label:            int           # 1 = Risk, 0 = Non-Risk
    sampling_rate_hz: float
    signal:           np.ndarray    # (N, 14) full signal
    windows:          Optional[np.ndarray] = None  # (W, window_samples, 14)


@dataclass
class Dataset:
    records: list[TrialRecord] = field(default_factory=list)

    # ── Accessors used by feature_extractor.py and train.py ──────────────

    @property
    def X(self) -> np.ndarray:
        """
        All windows stacked: shape (total_windows, window_samples, 14).
        Pass each window to the feature extractor to get a flat feature vector.
        """
        return np.vstack([r.windows for r in self.records]).astype(np.float32)

    @property
    def y(self) -> np.ndarray:
        """
        Label per window — participant label propagated to all its windows.
        Shape: (total_windows,)   dtype: int32   values: 0 or 1
        """
        labels = []
        for r in self.records:
            labels.extend([r.label] * len(r.windows))
        return np.array(labels, dtype=np.int32)

    @property
    def groups(self) -> np.ndarray:
        """
        Participant index per window.
        Pass this to sklearn's LeaveOneGroupOut() for LOSO cross-validation.
        All windows from the same participant always share the same index,
        so all trials from the same person are never split across train/test.
        Shape: (total_windows,)
        """
        seen = {}
        idx  = 0
        for r in self.records:
            if r.participant_id not in seen:
                seen[r.participant_id] = idx
                idx += 1

        groups = []
        for r in self.records:
            groups.extend([seen[r.participant_id]] * len(r.windows))
        return np.array(groups, dtype=np.int32)

    @property
    def participant_ids(self) -> list[str]:
        """Unique participant IDs in the order they were loaded."""
        seen = []
        for r in self.records:
            if r.participant_id not in seen:
                seen.append(r.participant_id)
        return seen

    def summary(self) -> pd.DataFrame:
        """Per-trial breakdown with class balance totals."""
        rows = []
        for r in self.records:
            rows.append({
                "participant_id": r.participant_id,
                "trial_num":      r.trial_num,
                "walk_num":       r.walk_num,
                "label":          "Risk" if r.label == 1 else "Non-Risk",
                "hz":             round(r.sampling_rate_hz, 2),
                "samples":        len(r.signal),
                "duration_s":     round(len(r.signal) / r.sampling_rate_hz, 1),
                "windows":        len(r.windows) if r.windows is not None else 0,
            })
        df = pd.DataFrame(rows)

        total_w  = df["windows"].sum()
        risk_w   = df.loc[df["label"] == "Risk",     "windows"].sum()
        norisk_w = df.loc[df["label"] == "Non-Risk", "windows"].sum()

        n_risk_p   = df.loc[df["label"] == "Risk",     "participant_id"].nunique()
        n_norisk_p = df.loc[df["label"] == "Non-Risk", "participant_id"].nunique()

        print(
            f"\n{'─' * 65}\n"
            f"  Participants : {df['participant_id'].nunique():3d}  "
            f"(Risk={n_risk_p}, Non-Risk={n_norisk_p})\n"
            f"  Records loaded : {len(df):3d}  "
            f"(~{len(df) // df['participant_id'].nunique()} per participant)\n"
            f"  Total windows  : {total_w:3d}  "
            f"(Risk={risk_w} [{100 * risk_w / max(total_w,1):.1f}%],  "
            f"Non-Risk={norisk_w} [{100 * norisk_w / max(total_w,1):.1f}%])\n"
            f"  Window shape   : (~{int(df['hz'].median() * WINDOW_SEC)} samples, 14 channels)\n"
            f"{'─' * 65}"
        )
        return df


# ─────────────────────────── HELPERS ────────────────────────────────────────

def _infer_hz(df: pd.DataFrame, filepath: str) -> float:
    """
    Derive sampling rate from the Duration column and row count.
    Example: 103 rows, Duration = 17.06 s → 103 / 17.06 ≈ 6.03 Hz.
    """
    duration = float(df[DURATION_COL].iloc[0])
    n        = len(df)
    if duration <= 0:
        warnings.warn(f"{Path(filepath).name}: Duration <= 0 — defaulting to 6 Hz.")
        return 6.0
    return round(n / duration, 4)


def _make_windows(signal: np.ndarray, hz: float) -> np.ndarray:
    """
    Slice (N, 14) signal into overlapping fixed-length windows.
    Returns (W, window_samples, 14). Last partial window is dropped.

    If signal is shorter than one window (rare), edge-pads and returns
    one window with a warning.
    """
    win_samples  = int(round(hz * WINDOW_SEC))
    step_samples = max(1, int(win_samples * (1 - OVERLAP)))

    if len(signal) < win_samples:
        warnings.warn(
            f"Signal length {len(signal)} < window size {win_samples} samples. "
            "Edge-padding to produce one window."
        )
        pad    = win_samples - len(signal)
        signal = np.pad(signal, ((0, pad), (0, 0)), mode="edge")
        return signal[np.newaxis].astype(np.float32)

    windows = []
    start   = 0
    while start + win_samples <= len(signal):
        windows.append(signal[start : start + win_samples])
        start += step_samples

    return np.array(windows, dtype=np.float32)  # (W, win_samples, 14)


def _check_columns(df: pd.DataFrame, filepath: str) -> bool:
    """Return False (and warn) if any required signal columns are absent."""
    missing = [c for c in SIGNAL_COLS if c not in df.columns]
    if missing:
        warnings.warn(
            f"{Path(filepath).name}: missing columns {missing} — skipping file."
        )
        return False
    return True


def _fill_nans(signal: np.ndarray, fname: str) -> np.ndarray:
    """Replace NaNs with per-column means. Warns if any are found."""
    n_nan = int(np.isnan(signal).sum())
    if n_nan:
        warnings.warn(f"{fname}: {n_nan} NaN value(s) replaced with column means.")
        col_means        = np.nanmean(signal, axis=0)
        row_idx, col_idx = np.where(np.isnan(signal))
        signal[row_idx, col_idx] = col_means[col_idx]
    return signal


def _discover_walk_files(data_dir: Path) -> list[Path]:
    """
    Walk through the nested folder structure and collect all Walk CSV files.

    Structure: data_dir / ps{XX} / Trial {N} / Walk {N}.csv

    Returns a sorted list of Path objects for Walk 1 and Walk 2 files only.
    """
    walk_files = []

    # Iterate over participant folders (ps01, ps02, ... ps34)
    for participant_folder in sorted(data_dir.iterdir()):
        if not participant_folder.is_dir():
            continue
        if not participant_folder.name.lower().startswith("ps"):
            continue

        # Iterate over trial folders (Trial 0, Trial 1, Trial 2)
        for trial_folder in sorted(participant_folder.iterdir()):
            if not trial_folder.is_dir():
                continue
            if not trial_folder.name.lower().startswith("trial"):
                continue

            # Collect Walk 1 and Walk 2 CSV files
            for csv_file in sorted(trial_folder.iterdir()):
                if csv_file.suffix.lower() != ".csv":
                    continue
                # Match "Walk 1" or "Walk 2" (case-insensitive, no extension)
                stem = csv_file.stem.strip()
                if stem in WALK_FILE_NAMES:
                    walk_files.append(csv_file)

    return sorted(walk_files)


# ─────────────────────────── MAIN LOADER ────────────────────────────────────

def load_dataset(
    data_dir:   Path = DATA_DIR,
    label_file: Path = LABEL_FILE,
    verbose:    bool = True,
) -> Dataset:
    """
    Load all Walk CSV files from the nested Signal_Data folder,
    attach TUG_Risk labels from ParticipantsData.xlsx,
    apply sliding-window segmentation, and return a Dataset object.

    Parameters
    ----------
    data_dir   : path to the Signal_Data folder
    label_file : path to ParticipantsData.xlsx
    verbose    : if True, print one status line per loaded file

    Returns
    -------
    Dataset
        .X       → np.ndarray  (total_windows, window_samples, 14)
        .y       → np.ndarray  (total_windows,)   1=Risk, 0=Non-Risk
        .groups  → np.ndarray  (total_windows,)   participant index for LOSO
    """

    # ── 1. Load and validate label metadata ─────────────────────────────
    label_path = Path(label_file)
    if not label_path.exists():
        raise FileNotFoundError(
            f"Label file not found: '{label_file}'\n"
            f"Expected at: data/Participants_Information/ParticipantsData.xlsx"
        )

    # Read Excel file
    meta = pd.read_csv(label_path, encoding="utf-8-sig")
    meta.columns = meta.columns.str.strip()
    meta[LABEL_ID_COL] = meta[LABEL_ID_COL].astype(str).str.strip().str.lower()
    meta[LABEL_COL]    = meta[LABEL_COL].astype(str).str.strip()

    unknown = set(meta[LABEL_COL].unique()) - set(LABEL_MAP)
    if unknown:
        raise ValueError(
            f"Unexpected value(s) in '{LABEL_COL}': {unknown}\n"
            f"Expected exactly: {set(LABEL_MAP.keys())}"
        )

    label_lookup = dict(zip(
        meta[LABEL_ID_COL],
        meta[LABEL_COL].map(LABEL_MAP).astype(int)
    ))
    print(f"Labels loaded: {len(label_lookup)} participants  |  "
          f"Risk={sum(v==1 for v in label_lookup.values())}  "
          f"Non-Risk={sum(v==0 for v in label_lookup.values())}")

    # ── 2. Discover all Walk CSV files ───────────────────────────────────
    csv_files = _discover_walk_files(Path(data_dir))
    if not csv_files:
        raise FileNotFoundError(
            f"No Walk CSV files found in '{data_dir}'.\n"
            f"Expected structure: {data_dir}/ps01/Trial 0/Walk 1.csv"
        )
    print(f"Discovered {len(csv_files)} Walk CSV files\n")

    # ── 3. Compute global sampling rate from all valid files ─────────────
    # One consistent hz ensures every window has the same sample count,
    # which is required for np.vstack() to work in Dataset.X.
    all_hz = []
    for filepath in csv_files:
        try:
            df_tmp = pd.read_csv(filepath)
            if _check_columns(df_tmp, str(filepath)) and DURATION_COL in df_tmp.columns:
                all_hz.append(_infer_hz(df_tmp, str(filepath)))
        except Exception:
            pass

    if not all_hz:
        raise RuntimeError("No valid CSV files found to infer sampling rate.")

    global_hz   = float(np.median(all_hz))
    win_samples = int(round(global_hz * WINDOW_SEC))
    print(
        f"Sampling rates — "
        f"min={min(all_hz):.2f}  max={max(all_hz):.2f}  "
        f"median={global_hz:.2f} Hz\n"
        f"Window size = {win_samples} samples  "
        f"({WINDOW_SEC}s × {global_hz:.2f}Hz)  "
        f"overlap = {int(OVERLAP*100)}%\n"
    )

    # ── 4. Load each file ────────────────────────────────────────────────
    dataset = Dataset()
    skipped = []

    for filepath in csv_files:
        fname = filepath.name

        try:
            df = pd.read_csv(filepath)
        except Exception as e:
            warnings.warn(f"{fname}: could not read file — {e}")
            skipped.append(fname)
            continue

        if not _check_columns(df, str(filepath)):
            skipped.append(fname)
            continue

        # Extract participant ID from folder name (e.g. ps32)
        pid = filepath.parent.parent.name.strip().lower()

        # Extract trial number from file path (folder name like "Trial 0")
        trial_folder_name = filepath.parent.name         # e.g. "Trial 1"
        try:
            trial_num = int(trial_folder_name.split()[-1])
        except (ValueError, IndexError):
            trial_num = 0

        # Extract walk number from filename (e.g. "Walk 1" → 1)
        try:
            walk_num = int(filepath.stem.split()[-1])
        except (ValueError, IndexError):
            walk_num = 0

        # Check label exists
        if pid not in label_lookup:
            warnings.warn(
                f"{fname}: participant '{pid}' not found in label file — skipping."
            )
            skipped.append(fname)
            continue

        # Filter to Walk rows only (Walk files should already be Walk-only,
        # but we filter defensively in case the Type column exists)
        if TYPE_COL in df.columns:
            df_type   = df[TYPE_COL].astype(str).str.strip()
            walk_mask = df_type.isin(WALK_TYPES)
            df        = df[walk_mask].reset_index(drop=True)
            if len(df) == 0:
                warnings.warn(f"{fname}: no Walk rows after filter — skipping.")
                skipped.append(fname)
                continue

        label  = label_lookup[pid]
        signal = _fill_nans(df[SIGNAL_COLS].to_numpy(dtype=np.float32), fname)
        wins   = _make_windows(signal, global_hz)

        dataset.records.append(TrialRecord(
            participant_id   = pid,
            trial_num        = trial_num,
            walk_num         = walk_num,
            label            = label,
            sampling_rate_hz = global_hz,
            signal           = signal,
            windows          = wins,
        ))

        if verbose:
            print(
                f"  {pid}  Trial {trial_num}  Walk {walk_num}  "
                f"{'Risk    ' if label == 1 else 'Non-Risk'}  "
                f"samples={len(signal):4d}  windows={len(wins):2d}"
            )

    # ── 5. Post-load diagnostics ─────────────────────────────────────────
    if skipped:
        print(f"\nSkipped {len(skipped)} file(s): {skipped}")

    if not dataset.records:
        raise RuntimeError(
            "No records were loaded successfully.\n"
            "Check that DATA_DIR and LABEL_FILE paths are correct and "
            "that Signal_Data contains ps01–ps34 participant folders."
        )

    # Check each participant has the expected number of records (3 trials × 2 walks = 6)
    trial_counts = Counter(r.participant_id for r in dataset.records)
    unexpected   = {pid: n for pid, n in trial_counts.items() if n != 6}
    if unexpected:
        print(f"\n  Note: Some participants have unexpected record counts "
              f"(expected 6 = 3 trials × 2 walks):")
        for pid, n in sorted(unexpected.items()):
            print(f"    {pid}: {n} records")

    return dataset


# ─────────────────────────── ENTRY POINT ────────────────────────────────────

if __name__ == "__main__":
    dataset = load_dataset()

    print("\nArray shapes:")
    print(f"  X.shape      = {dataset.X.shape}")
    print(f"  y.shape      = {dataset.y.shape}")
    print(f"  groups.shape = {dataset.groups.shape}")

    print("\nPer-participant summary:")
    print(f"  {'ID':<8} {'Label':<10} {'Records':<10} {'Windows'}")
    print(f"  {'─'*8} {'─'*10} {'─'*10} {'─'*7}")
    for pid in dataset.participant_ids:
        records = [r for r in dataset.records if r.participant_id == pid]
        wins    = sum(len(r.windows) for r in records)
        label   = "Risk" if records[0].label == 1 else "Non-Risk"
        print(f"  {pid:<8} {label:<10} {len(records):<10} {wins}")

    print("\nDataset summary:")
    dataset.summary()