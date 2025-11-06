"""
EDA Signal Processing Script
----------------------------
This script reads EDA (electrodermal activity) data from EDF files and corresponding marker data from Excel files.
It applies low-pass filtering, computes statistics for specific time windows, and saves the results to a text file.

Functions:
    - second_compute: Compute total seconds between timestamps.
    - butter_bandpass / butter_lowpass: Create Butterworth filter coefficients.
    - bandpass_filter / lowpass_filter: Apply Butterworth filtering.
    - moving_average: Compute moving average for smoothing.
    - picshow: Plot and save signal segments.
    - calculate_statistics: Compute mean, max, min, std, and variance of a list.
    - Compute_NSCR: Core function for EDA signal analysis.

Author: Your Name
Date: 2025-11-06
Repository: https://github.com/<your_username>/<repo_name>
"""

import os
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.signal import butter, filtfilt
from matplotlib.font_manager import FontProperties
import matplotlib.font_manager as fm

# ----------------------------
# Font Configuration
# ----------------------------
font_path = 'C:\\Windows\\Fonts\\simhei.ttf'  # For Windows Chinese font support
my_font = fm.FontProperties(fname=font_path, size=12)


# ----------------------------
# Utility Functions
# ----------------------------
def second_compute(video_start_index: datetime) -> int:
    """Compute total seconds between timestamps."""
    return int(video_start_index.total_seconds())


def butter_bandpass(lowcut: float, highcut: float, fs: int, order: int = 2):
    """Design a Butterworth bandpass filter."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    return butter(order, [low, high], btype='band')


def butter_lowpass(cutoff: float, fs: int, order: int = 2):
    """Design a Butterworth low-pass filter."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    return butter(order, normal_cutoff, btype='low', analog=False)


def bandpass_filter(data, lowcut, highcut, fs, order=2):
    """Apply a bandpass filter to data."""
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    return filtfilt(b, a, data)


def lowpass_filter(data, cutoff, fs, order=2):
    """Apply a low-pass filter to data."""
    b, a = butter_lowpass(cutoff, fs, order)
    return filtfilt(b, a, data)


def moving_average(data, window_size: int):
    """Compute moving average."""
    return np.convolve(data, np.ones(window_size) / window_size, mode='valid')


def picshow(signal, name: str):
    """Plot and save EDA signal segments."""
    plt.figure(figsize=(10, 3))
    plt.plot(range(len(signal)), signal)
    plt.title(f'{name}', fontproperties=my_font)
    os.makedirs("signal_result", exist_ok=True)
    plt.savefig(f"signal_result/{name}.png", dpi=300)
    plt.close()


def calculate_statistics(data: np.ndarray) -> dict:
    """
    Calculate mean, max, min, std, and variance of a signal.
    """
    return {
        "均值": np.mean(data),
        "最大值": np.max(data),
        "最小值": np.min(data),
        "标准差": np.std(data),
        "方差": np.var(data)
    }


# ----------------------------
# Core Function
# ----------------------------
def Compute_NSCR(exce_PATH: str, edf_file: str, name: str):
    """
    Process EDA data, compute segment statistics, and save results.

    Args:
        exce_PATH (str): Path to Excel file with time markers.
        edf_file (str): Path to EDF file containing EDA data.
        name (str): Subject or session name.
    """
    try:
        df = pd.read_excel(exce_PATH, sheet_name=None)
        markers = df["标识"]
        p_name = [markers["Marker"][3 + i * 4] for i in range(4)]
        v = [markers["Time"][4 + i * 4] for i in range(4)]
        p = [markers["Time"][5 + i * 4] for i in range(4)]

        raw = mne.io.read_raw_edf(edf_file, preload=True)
        idx1 = raw.ch_names.index('EDA - EDA100C')
        time1 = datetime.strptime(str(raw.info['meas_date'])[:-6], '%Y-%m-%d %H:%M:%S')

        signal, _ = raw[idx1, :]
        signal = signal[0]

        fs = 2000
        highcut = 0.05
        order = 2

        filtered_signal = lowpass_filter(signal, highcut, fs, order)

        # Analyze 4 conditions
        for i in range(4):
            s_v = second_compute(v[i] - time1)
            s_s = second_compute(p[i] - time1)

            # Compute baseline segment
            a = filtered_signal[int(s_v * fs):int((s_v + 60) * fs)]
            apx = calculate_statistics(a)

            # Compute active segments (1–8 min)
            results = [calculate_statistics(
                filtered_signal[int((s_s + 60 * j) * fs):int((s_s + 60 * (j + 1)) * fs)]
            ) for j in range(8)]

            # Rest segment (after 8 min + 30s)
            s_r = s_s + 60 * 8 + 30
            c = filtered_signal[int(s_r * fs):int((s_r + 60) * fs)]
            cpx = calculate_statistics(c)

            # Save results
            output_line = f"{name} {p_name[i][0]} {apx} {' '.join(map(str, results))} {cpx}\n"
            with open("new_SCL.txt", "a+", encoding="utf-8") as f:
                f.write(output_line)

    except Exception as e:
        print(f"[Error] Failed to process {name}: {e}")


# ----------------------------
# Main Execution
# ----------------------------
if __name__ == "__main__":
    root_path = r'H:\lwd\智能靠背2.0\声光协同2.1PSG'

    for folder in os.listdir(root_path):
        psg_dir = os.path.join(root_path, folder)
        excel_files = [f for f in os.listdir(psg_dir) if f.endswith('.xlsx')]
        if not excel_files:
            continue

        eda_dir = psg_dir.replace("PSG", "EDA")
        edf_files = [f for f in os.listdir(eda_dir) if f.endswith('.edf')]

        if not edf_files:
            continue

        exce_path = os.path.join(psg_dir, excel_files[0])
        edf_path = os.path.join(eda_dir, edf_files[0])
        name = excel_files[0][:-5]

        Compute_NSCR(exce_path, edf_path, name)
