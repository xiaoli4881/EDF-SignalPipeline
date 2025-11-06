"""
EDA Signal Processing Script
----------------------------
This script processes EDA (electrodermal activity) data from EDF files and extracts SCR-related 
features based on marker times provided in Excel files. It applies bandpass filtering and counts 
zero-crossings (or peaks) as SCR events.

Functions:
    - picshow: Plot and visualize EDA signal.
    - second_compute: Convert timedelta to total seconds.
    - vis: Count zero crossings (approximating SCR peaks).
    - butter_* and filter_*: Apply different Butterworth filters.
    - Compute_NSCR: Main analysis function for SCR computation.

Author: Your Name
Date: 2025-11-06
Repository: https://github.com/<your_username>/<repo_name>
"""

import os
from datetime import datetime
import numpy as np
import pandas as pd
import mne
import neurokit2 as nk
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.signal import find_peaks


# ----------------------------
# Font settings for Chinese
# ----------------------------
font_path = 'SimHei.ttf'  # Ensure the font file exists
font_prop = fm.FontProperties(fname=font_path, size=16)


# ----------------------------
# Visualization
# ----------------------------
def picshow(flow_th_signal1, name: str):
    """Plot and visualize a signal segment."""
    plt.figure(figsize=(10, 3))
    plt.plot(range(len(flow_th_signal1)), flow_th_signal1)
    plt.title(f'{name}', fontproperties=font_prop)
    plt.show()


# ----------------------------
# Time and counting functions
# ----------------------------
def second_compute(video_start_index) -> int:
    """Convert timedelta to total seconds (integer)."""
    return int(video_start_index.total_seconds())


def vis(y: np.ndarray) -> int:
    """Count zero-crossings in the signal (used as SCR event approximation)."""
    zero_crossings = np.sum(np.diff(np.sign(y)) != 0) // 2
    return int(round(zero_crossings))


# Alternative SCR peak detection using NeuroKit (optional)
# def vis(y):
#     eda_signals, info = nk.eda_process(y, sampling_rate=2000)
#     d = nk.eda_intervalrelated(eda_signals, sampling_rate=2000)
#     return int(d["SCR_Peaks_N"][0])


# ----------------------------
# Filters
# ----------------------------
def butter_highpass(cutoff, fs, order=2):
    """Create a Butterworth high-pass filter."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    return butter(order, normal_cutoff, btype='high', analog=False)


def highpass_filter(data, cutoff, fs, order=2):
    """Apply a high-pass filter to data."""
    b, a = butter_highpass(cutoff, fs, order)
    return filtfilt(b, a, data)


def butter_bandpass(lowcut, highcut, fs, order=2):
    """Create a Butterworth band-pass filter."""
    nyq = 0.5 * fs
    low, high = lowcut / nyq, highcut / nyq
    return butter(order, [low, high], btype='band')


def butter_lowpass(cutoff, fs, order=2):
    """Create a Butterworth low-pass filter."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    return butter(order, normal_cutoff, btype='low', analog=False)


def bandpass_filter(data, lowcut, highcut, fs, order=2):
    """Apply a band-pass filter."""
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    return filtfilt(b, a, data)


def lowpass_filter(data, cutoff, fs, order=2):
    """Apply a low-pass filter."""
    b, a = butter_lowpass(cutoff, fs, order)
    return filtfilt(b, a, data)


def moving_average(data, window_size):
    """Compute moving average for smoothing."""
    return np.convolve(data, np.ones(window_size) / window_size, mode='valid')


# ----------------------------
# Core SCR Calculation Function
# ----------------------------
def Compute_NSCR(exce_PATH: str, edf_file: str, name: str):
    """
    Compute SCR-related statistics from EDA signal based on marker timestamps.
    Saves results into 'new_SCRN.txt'.

    Args:
        exce_PATH (str): Path to Excel file containing marker times.
        edf_file (str): Path to EDF file with EDA channel.
        name (str): Subject or session name.
    """
    try:
        # Load marker data
        df = pd.read_excel(exce_PATH, sheet_name=None)
        p_name = [df["标识"]["Marker"][3 + i * 4] for i in range(4)]
        v = [df["标识"]["Time"][4 + i * 4] for i in range(4)]  # Video start
        p = [df["标识"]["Time"][5 + i * 4] for i in range(4)]  # Mode start

        # Load EDA data
        raw = mne.io.read_raw_edf(edf_file, preload=True)
        idx1 = raw.ch_names.index('EDA - EDA100C')
        time1 = datetime.strptime(str(raw.info['meas_date'])[:-6], '%Y-%m-%d %H:%M:%S')
        flow_th_signal1, _ = raw[idx1, :]
        flow_th_signal1 = flow_th_signal1[0]

        # Apply band-pass filter
        fs = 2000
        lowcut, highcut, order = 0.05, 0.25, 2
        flow_th_signal = bandpass_filter(flow_th_signal1, lowcut, highcut, fs, order)

        # Remove DC offset
        flow_th_signal_1min = flow_th_signal - np.mean(flow_th_signal)

        # Process 4 marker conditions
        for i in range(4):
            s_v = second_compute(v[i] - time1)
            a = flow_th_signal_1min[int(s_v * fs):int((s_v + 60) * fs)]
            apx = vis(a)

            s_s = second_compute(p[i] - time1)
            results = []
            for j in range(8):
                seg = flow_th_signal_1min[int((s_s + 60 * j) * fs):int((s_s + 60 * (j + 1)) * fs)]
                results.append(vis(seg))

            # Rest period after 8 min + 30s
            s_r = s_s + 60 * 8 + 30
            c = flow_th_signal_1min[int(s_r * fs):int((s_r + 60) * fs)]
            cpx = vis(c)

            # Save results
            output_line = f"{name} {p_name[i][0]} {apx} {' '.join(map(str, results))} {cpx}\n"
            with open("new_SCRN.txt", "a+", encoding="utf-8") as f:
                f.write(output_line)

    except Exception as e:
        print(f"[Error] Failed to process {name}: {e}")


# ----------------------------
# Batch Processing Main
# ----------------------------
if __name__ == "__main__":
    file_path = r'H:\lwd\智能靠背2.0\声光协同2.1PSG'

    for folder in os.listdir(file_path):
        p = os.path.join(file_path, folder)
        txt_files = [f for f in os.listdir(p) if f.endswith('.xlsx')]
        if not txt_files:
            continue

        txt_path = os.path.join(p, txt_files[0])
        eda_path = p.replace("PSG", "EDA")

        if not os.path.exists(eda_path):
            print(f"[Warning] Missing EDA folder for {folder}")
            continue

        edf_files = [f for f in os.listdir(eda_path) if f.endswith('.edf')]
        if not edf_files:
            print(f"[Warning] No EDF file found for {folder}")
            continue

        edf_path = os.path.join(eda_path, edf_files[0])
        name = txt_files[0][:-5]

        Compute_NSCR(txt_path, edf_path, name)
        print(f"[OK] Finished processing: {name}")
