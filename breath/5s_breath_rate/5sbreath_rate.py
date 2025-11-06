"""
Sync Breath Rate Analysis
--------------------------
This script synchronizes and compares breath rate data between
PSG EDF recordings and smart mat monitoring data.

Functions:
- Extract event timestamps from a text file.
- Locate matching time intervals in smart mat Excel data.
- Compute and compare breath rate values from PSG EDF and mat data.

Author: weidongli
Date: 2025-11-06
Repository: https://github.com/xiaoli4881/EDF-SignalPipeline
"""

import os
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from datetime import datetime
from psg_time_value import breath_rate


# ------------------------------------------------------------
# Function: Extract timestamps from event text file
# ------------------------------------------------------------
def txt_time_get(path: str) -> list:
    """
    Extract timestamps from a monitoring event text file.

    Args:
        path (str): Path to the text file containing event timestamps.

    Returns:
        list: A list of extracted timestamps (as strings).
    """
    timestamps = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            print(line[-20:-8])
            timestamps.append(line[-27:-8])
    return timestamps


# ------------------------------------------------------------
# Function: Extract breath rate subset from Excel data
# ------------------------------------------------------------
def app_time_get(path: str, start_time: str, keep_time: int):
    """
    Extract a segment of breath rate data from Excel based on target start time.

    Args:
        path (str): Path to the Excel file.
        start_time (str): Reference timestamp to locate the starting row.
        keep_time (int): Number of subsequent rows (e.g., seconds) to extract.

    Returns:
        tuple: (closest_time, subset_series)
    """
    df = pd.read_excel(path)
    df["MEASURE_DATETIME"] = pd.to_datetime(df["MEASURE_DATETIME"])

    target_time = pd.to_datetime(start_time)
    df["time_diff"] = (df["MEASURE_DATETIME"] - target_time).abs()

    closest_index = df["time_diff"].idxmin()
    subset = df.iloc[closest_index:closest_index + keep_time]["FRST_RSP_RATE"]

    print(f"\nClosest time: {df.loc[closest_index, 'MEASURE_DATETIME']}")
    print(f"Row index: {closest_index}")
    print(f"Subset length: {len(subset)}")

    return df.loc[closest_index, "MEASURE_DATETIME"], subset


# ------------------------------------------------------------
# Main execution
# ------------------------------------------------------------
if __name__ == "__main__":
    # --- File paths ---
    event_path = "监测垫事件时间.txt"
    mat_path = "5sec_SC62002138.xlsx"
    psg_path = "1.edf"

    # --- Step 1: Read timestamps ---
    timestamps = txt_time_get(event_path)

    # --- Step 2: Extract 10 intervals (each corresponds to body posture / activity) ---
    conditions = [
        (0, 60),   # prone 5min
        (2, 60),   # left side 5min
        (4, 60),   # right side 5min
        (6, 60),   # supine 5min
        (8, 12),   # supine 1min
        (10, 60),  # head of bed 5min
        (12, 12),  # sitting middle 1min
        (14, 12),  # sitting side 1min
        (16, 12),  # sitting foot 1min
        (18, 60),  # final 5min
    ]

    mat_values, psg_values, matched_times = [ ], [ ], [ ]

    for idx, (y_idx, keep) in enumerate(conditions):
        print(f"\n=== Condition {idx+1} | Timestamp index {y_idx} | Duration {keep}s ===")
        start_time, subset = app_time_get(mat_path, timestamps[y_idx], keep_time=keep)
        mat_values.append(list(subset))
        matched_times.append(str(start_time))

    # --- Step 3: Extract corresponding PSG breath rate ---
    segment_lengths = [360]  # Example duration, update if needed

    for i, time_point in enumerate(matched_times):
        print(f"\nProcessing PSG segment {i+1} ...")
        duration = segment_lengths[0] if i < len(segment_lengths) else 60
        rate = breath_rate(psg_path, time2=time_point, lent=[duration])
        print(f"PSG Breath Rate: {rate}")
        psg_values.append(rate)

        # Append results to file
        with open("new_value.txt", "a+", encoding="utf-8") as f:
            f.write(str(rate) + "\n")

    print("\n=== Summary ===")
    print("Mat data segments:", len(mat_values))
    print("PSG data segments:", len(psg_values))
    print("Matched times:", matched_times)

