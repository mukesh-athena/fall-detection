"""
video_feedback.py
=================
Analyses a pre-recorded PNG image sequence and gives fall risk feedback
using the trained SVM model.

Usage:
    python video_feedback.py --folder fall-01-cam0-rgb --label fall
    python video_feedback.py --folder adl-01-cam0-rgb  --label adl

Install requirements:
    pip install mediapipe opencv-python
"""

import os
import sys
import argparse
import warnings
import pickle
import urllib.request
import numpy as np
import cv2

warnings.filterwarnings("ignore")

# ─────────────────────────── CONFIG ──────────────────────────────────────────

MODEL_FILE   = "models/model_results.pkl"
SCALER_FILE  = "models/scaler_params.npy"
DATA_DIR     = "data"
MODEL_URL    = ("https://storage.googleapis.com/mediapipe-models/"
                "pose_landmarker/pose_landmarker_lite/float16/1/"
                "pose_landmarker_lite.task")
MODEL_LOCAL  = "pose_landmarker.task"

# MediaPipe landmark indices
# 11=left_shoulder  12=right_shoulder
# 23=left_hip       24=right_hip
# 25=left_knee      26=right_knee
# 27=left_ankle     28=right_ankle
LANDMARK_IDS = [11, 12, 23, 24, 25, 26, 27, 28]

WINDOW_SIZE  = 25
OVERLAP      = 0.5
HZ           = 6.03


# ─────────────────────────── LOAD MODEL ──────────────────────────────────────

def load_model_and_scaler():
    for f in [MODEL_FILE, SCALER_FILE]:
        if not os.path.exists(f):
            print(f"ERROR: '{f}' not found. Run train.py first.")
            sys.exit(1)
    with open(MODEL_FILE, "rb") as f:
        model_data = pickle.load(f)
    scaler_data = np.load(SCALER_FILE, allow_pickle=True).item()
    print(f"  Model  loaded : {MODEL_FILE}")
    print(f"  Scaler loaded : {SCALER_FILE}")
    return model_data, scaler_data


# ─────────────────────────── LOAD FRAMES ─────────────────────────────────────

def load_frames(folder):
    if not os.path.exists(folder):
        print(f"ERROR: Folder not found: '{folder}'")
        sys.exit(1)
    paths = sorted([
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(".png")
    ])
    if not paths:
        print(f"ERROR: No PNG files in '{folder}'")
        sys.exit(1)
    print(f"  {len(paths)} frames in '{folder}'")
    return paths


# ─────────────────────── POSE EXTRACTION ─────────────────────────────────────

def extract_landmarks(frame_paths):
    """
    Extract body landmarks from each frame using MediaPipe.
    Supports both new API (0.10.30+) and legacy API.
    """
    try:
        import mediapipe as mp
    except ImportError:
        print("ERROR: mediapipe not installed. Run: pip install mediapipe")
        sys.exit(1)

    # Try new Tasks API first (mediapipe >= 0.10.x)
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python.vision import (
            PoseLandmarker, PoseLandmarkerOptions, RunningMode
        )

        if not os.path.exists(MODEL_LOCAL):
            print(f"  Downloading pose model (~7MB)...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_LOCAL)
            print(f"  Saved to {MODEL_LOCAL}")

        options = PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=MODEL_LOCAL),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.3,
            min_pose_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        detector = PoseLandmarker.create_from_options(options)

        seq      = []
        detected = 0

        for i, path in enumerate(frame_paths):
            img = cv2.imread(path)
            if img is None:
                seq.append(None)
                continue
            try:
                mp_img = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                )
                res = detector.detect(mp_img)
                if res.pose_landmarks and len(res.pose_landmarks) > 0:
                    lm  = res.pose_landmarks[0]
                    row = []
                    for idx in LANDMARK_IDS:
                        row.extend([lm[idx].x, lm[idx].y,
                                    lm[idx].visibility])
                    seq.append(np.array(row, dtype=np.float32))
                    detected += 1
                else:
                    seq.append(None)
            except Exception:
                seq.append(None)

            if (i + 1) % 30 == 0:
                print(f"    {i+1}/{len(frame_paths)} frames "
                      f"(detected: {detected})")

        detector.close()

    except Exception as e:
        # Fallback to legacy API
        print(f"  Note: Trying legacy MediaPipe API ({e})")
        try:
            mp_pose = mp.solutions.pose
            pose    = mp_pose.Pose(
                static_image_mode=True,
                model_complexity=1,
                min_detection_confidence=0.3,
            )

            seq      = []
            detected = 0

            for i, path in enumerate(frame_paths):
                img = cv2.imread(path)
                if img is None:
                    seq.append(None)
                    continue
                try:
                    res = pose.process(
                        cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    if res.pose_landmarks:
                        lm  = res.pose_landmarks.landmark
                        row = []
                        for idx in LANDMARK_IDS:
                            row.extend([lm[idx].x, lm[idx].y,
                                        lm[idx].visibility])
                        seq.append(np.array(row, dtype=np.float32))
                        detected += 1
                    else:
                        seq.append(None)
                except Exception:
                    seq.append(None)

                if (i + 1) % 30 == 0:
                    print(f"    {i+1}/{len(frame_paths)} frames "
                          f"(detected: {detected})")

            pose.close()

        except Exception as e2:
            print(f"ERROR: MediaPipe failed: {e2}")
            sys.exit(1)

    print(f"  Pose detected in {detected}/{len(frame_paths)} frames")
    return seq


# ─────────────────────── SIGNAL CONVERSION ───────────────────────────────────

def landmarks_to_signal(seq):
    """Convert pose landmarks to 14-channel motion signal."""
    valid = [lm for lm in seq if lm is not None]
    if len(valid) < 10:
        return None

    arr = np.array(valid)   # (n, 24)

    hip_x  = (arr[:, 6]  + arr[:, 9])  / 2
    hip_y  = (arr[:, 7]  + arr[:, 10]) / 2
    sho_x  = (arr[:, 0]  + arr[:, 3])  / 2
    sho_y  = (arr[:, 1]  + arr[:, 4])  / 2

    vel_x      = np.gradient(hip_x)
    vel_y      = np.gradient(hip_y)
    vel_mag    = np.sqrt(vel_x**2 + vel_y**2) + 1.0
    tilt_x     = sho_x - hip_x
    tilt_y     = sho_y - hip_y
    tilt_z     = np.gradient(tilt_x)
    knee_diff  = arr[:, 12] - arr[:, 15]

    base  = np.column_stack([
        vel_x, vel_y, knee_diff,
        tilt_x, tilt_y, tilt_z,
        vel_mag,
    ])
    jerks  = np.gradient(base, axis=0)
    signal = np.hstack([base, jerks])
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    return signal.astype(np.float32)


# ─────────────────────────── WINDOWS ─────────────────────────────────────────

def make_windows(signal):
    step    = max(1, int(WINDOW_SIZE * (1 - OVERLAP)))
    windows = []
    start   = 0
    while start + WINDOW_SIZE <= len(signal):
        windows.append(signal[start: start + WINDOW_SIZE])
        start += step
    if not windows:
        pad    = WINDOW_SIZE - len(signal)
        signal = np.pad(signal, ((0, pad), (0, 0)), mode="edge")
        windows = [signal]
    return np.array(windows, dtype=np.float32)


# ─────────────────────────── PREDICTION ──────────────────────────────────────

def predict_risk(X_features, model_data, scaler_data):
    from sklearn.svm import SVC
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.pipeline import Pipeline

    mean   = scaler_data["mean"]
    scale  = scaler_data["scale"]
    X_test = (X_features - mean) / (scale + 1e-8)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

    X_train = np.load(os.path.join(DATA_DIR, "X_features.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_labels.npy"))
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_train = (X_train - mean) / (scale + 1e-8)

    best = model_data.get(
        "best_params", {"select__k": 10, "clf__C": 0.01})
    k = best.get("select__k", 10)
    C = best.get("clf__C", 0.01)

    pipe = Pipeline([
        ("select", SelectKBest(score_func=f_classif, k=k)),
        ("clf",    SVC(kernel="linear", class_weight="balanced",
                       probability=True, random_state=42, C=C)),
    ])
    pipe.fit(X_train, y_train)

    probs     = pipe.predict_proba(X_test)[:, 1]
    mean_prob = float(probs.mean())
    threshold = float(np.load("models/threshold.npy")[0])
    pred      = ("HIGH FALL RISK" if mean_prob >= threshold
                 else "LOW FALL RISK")

    return mean_prob, pred, threshold


# ─────────────────────────── MAIN ────────────────────────────────────────────

def run(folder, true_label=None):
    print(f"\n{'═' * 60}")
    print(f"  FALL RISK VIDEO ANALYSIS")
    print(f"{'═' * 60}")
    print(f"  Folder : {folder}")
    if true_label:
        print(f"  Label  : {true_label.upper()}")

    print(f"\n[1/5] Loading frames...")
    frames = load_frames(folder)

    print(f"\n[2/5] Loading model and scaler...")
    model_data, scaler_data = load_model_and_scaler()

    print(f"\n[3/5] Extracting pose landmarks via MediaPipe...")
    landmarks = extract_landmarks(frames)

    print(f"\n[4/5] Converting pose to motion signal...")
    signal = landmarks_to_signal(landmarks)
    if signal is None:
        print("ERROR: Not enough valid pose frames detected.")
        sys.exit(1)
    print(f"  Signal : {signal.shape}  (frames x 14 channels)")

    print(f"\n[5/5] Extracting features and predicting...")
    from feature_extractor import extract_all
    windows    = make_windows(signal)
    X_features = extract_all(windows, hz=HZ, verbose=False)
    print(f"  Windows  : {len(windows)}")
    print(f"  Features : {X_features.shape}")

    mean_prob, pred, threshold = predict_risk(
        X_features, model_data, scaler_data)

    print(f"\n{'━' * 60}")
    print(f"  RESULT")
    print(f"{'━' * 60}")
    print(f"  Prediction : {pred}")
    print(f"  Confidence : {mean_prob:.1%}  probability of fall risk")
    print(f"  Threshold  : {threshold:.2f}")
    if true_label:
        expected = ("HIGH FALL RISK"
                    if true_label.lower() == "fall"
                    else "LOW FALL RISK")
        outcome = "CORRECT" if pred == expected else "WRONG"
        print(f"  Expected   : {expected}")
        print(f"  Outcome    : {outcome}")
    print(f"{'━' * 60}\n")

    return mean_prob, pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fall risk analysis from PNG video sequence"
    )
    parser.add_argument("--folder", required=True,
                        help="Folder with PNG frames")
    parser.add_argument("--label", default=None,
                        choices=["fall", "adl", "normal"],
                        help="True label for verification")
    args = parser.parse_args()
    run(args.folder, args.label)