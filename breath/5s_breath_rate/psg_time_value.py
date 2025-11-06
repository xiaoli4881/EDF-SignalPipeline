"""
Breath Rate Analysis from PSG EDF Files
---------------------------------------
This module extracts respiratory rate information from PSG (Polysomnography)
EDF files using a combination of:
- Bandpass filtering
- AMPD (Automatic Multiscale Peak Detection)
- Zero-crossing detection

Functions:
- `bandpass_filter`: Apply Butterworth bandpass filter.
- `AMPD`: Detect peaks in quasi-periodic physiological signals.
- `find_zero_crossings`: Count zero crossings for signal cycle estimation.
- `vis`: Estimate respiration rate from a filtered signal segment.
- `breath_rate`: Load EDF, filter respiratory channels, and calculate
  breath rate over multiple segments.

Author: Your Name
Date: 2025-11-06
Repository: https://github.com/<your_username>/<repo_name>
"""

import mne
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
from datetime import datetime, timedelta
import statistics


# ------------------------------------------------------------
# Butterworth Bandpass Filter
# ------------------------------------------------------------
def butter_bandpass(lowcut, highcut, fs, order=2):
    """
    Create a Butterworth bandpass filter.

    Args:
        lowcut (float): Low cutoff frequency in Hz.
        highcut (float): High cutoff frequency in Hz.
        fs (int): Sampling frequency in Hz.
        order (int): Filter order.

    Returns:
        tuple: Filter coefficients (b, a)
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a


def bandpass_filter(data, lowcut, highcut, fs, order=2):
    """
    Apply a Butterworth bandpass filter to the signal.

    Args:
        data (array-like): Input signal.
        lowcut (float): Low cutoff frequency in Hz.
        highcut (float): High cutoff frequency in Hz.
        fs (int): Sampling frequency in Hz.
        order (int): Filter order.

    Returns:
        np.ndarray: Filtered signal.
    """
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    return filtfilt(b, a, data)


# ------------------------------------------------------------
# AMPD Algorithm
# ------------------------------------------------------------
def AMPD(data):
    """
    Implement the AMPD (Automatic Multiscale Peak Detection) algorithm.

    Args:
        data (np.ndarray): 1-D signal array.

    Returns:
        np.ndarray: Indices of detected peaks.
    """
    p_data = np.zeros_like(data, dtype=np.int32)
    count = data.shape[0]
    arr_rowsum = []

    for k in range(1, count // 2 + 1):
        row_sum = 0
        for i in range(k, count - k):
            if data[i] > data[i - k] and data[i] > data[i + k]:
                row_sum -= 1
        arr_rowsum.append(row_sum)

    min_index = np.argmin(arr_rowsum)
    max_window_length = min_index

    for k in range(1, max_window_length + 1):
        for i in range(k, count - k):
            if data[i] > data[i - k] and data[i] > data[i + k]:
                p_data[i] += 1

    return np.where(p_data == max_window_length)[0]


# ------------------------------------------------------------
# Zero-Crossing Detection
# ------------------------------------------------------------
def find_zero_crossings(data):
    """
    Compute indices of zero crossings in a signal.

    Args:
        data (np.ndarray): 1-D signal array.

    Returns:
        np.ndarray: Indices of zero crossings.
    """
    return np.where(np.diff(np.sign(data)))[0]


# ------------------------------------------------------------
# Respiration Rate Estimation
# ------------------------------------------------------------
def vis(y):
    """
    Estimate respiration rate using AMPD and zero-crossing analysis.

    Args:
        y (np.ndarray): Input filtered respiratory signal.

    Returns:
        int: Estimated breaths per minute (rounded).
    """
    peaks = AMPD(y)
    print("Detected peaks:", peaks)

    if len(peaks) >= 2:
        zero_crossings = np.sum(np.diff(np.sign(y[peaks[0]:peaks[-1]])) != 0) // 2
    else:
        zero_crossings = 0

    print("Zero crossings count:", zero_crossings)

    if zero_crossings > 1:
        zend = 60 / ((peaks[-1] - peaks[0]) / 512) * zero_crossings
        zero_cross_indices = find_zero_crossings(y[peaks[0]:peaks[-1]])
        print("Zero crossing indices:", zero_cross_indices)
    else:
        # fallback to peak-based frequency estimation
        peaks, _ = find_peaks(y)
        zend = 60 / ((peaks[-1] - peaks[0]) / 512) * (len(peaks) - 1)

    return round(zend)


# ------------------------------------------------------------
# Main Function: Breath Rate Extraction
# ------------------------------------------------------------
def breath_rate(path, time2, lent):
    """
    Extract respiratory rate from EDF file for a given start time and duration.

    Args:
        path (str): Path to EDF file.
        time2 (str): Target time string (format: '%Y-%m-%d %H:%M:%S').
        lent (list[int]): List of segment counts to analyze.

    Returns:
        list[int]: Estimated breath rates for each segment.
    """
    raw = mne.io.read_raw_edf(path, preload=True)
    idx = raw.ch_names.index("Thor")  # Respiratory channel

    # Parse recording start and target times
    start_time = datetime.strptime(str(raw.info["meas_date"])[:-6], "%Y-%m-%d %H:%M:%S")
    target_time = datetime.strptime(time2, "%Y-%m-%d %H:%M:%S")

    seconds_diff = int((target_time - start_time).total_seconds()) - 20
    signal, times = raw[idx, seconds_diff * 512:]
    signal = signal[0] - np.mean(signal[0])  # Centralize signal

    print(f"Signal length: {len(signal)} samples (offset: {seconds_diff}s)")

    rates = [ ]
    fs = 512
    duration = 20  # seconds per segment

    for i in range(lent):
        start_sample = i * 5 * fs
        end_sample = start_sample + fs * duration
        print(f"Processing samples {start_sample + seconds_diff * fs} → {end_sample + seconds_diff * fs}")

        segment = signal[start_sample:end_sample]
        filtered = bandpass_filter(segment, lowcut=0.04, highcut=0.42, fs=fs, order=2)

        rate = vis(filtered)
        print("*" * 50, f"Segment {i+1} → {rate} bpm", "*" * 50)
        rates.append(rate)

        # Optional: Save signal visualization
        # plt.figure(figsize=(12, 3))
        # plt.plot(filtered)
        # plt.title(f"Segment {i+1}")
        # plt.savefig(f"result_breath/segment_{i+1}.png")
        # plt.close()

    return rates


# Example (uncomment for testing)
# path = "E:\\data\\PSG\\subject.edf"
# rates = breath_rate(path, time2="2024-11-28 15:32:21", lent=[3])
# print(rates)
