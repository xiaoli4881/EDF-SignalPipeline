"""
ECG Signal Processing and Visualization
---------------------------------------
This module provides functions to preprocess ECG data using HeartPy,
including baseline wander removal and feature extraction.

Functions:
    - filter_and_visualise: Remove baseline wander from ECG signal.
    - zhibiao: Compute and visualize heart rate variability indicators.

Author: weidongli
Date: 2025-11-06
Repository: https://github.com/xiaoli4881/EDF-SignalPipeline
"""

import numpy as np
import matplotlib.pyplot as plt
import heartpy as hp


def filter_and_visualise(data: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    Remove baseline wander from ECG signal using HeartPy's filter.

    Args:
        data (np.ndarray): Raw ECG signal data.
        sample_rate (int): Sampling rate of the ECG signal (Hz).

    Returns:
        np.ndarray: Filtered ECG signal with baseline wander removed.
    """
    filtered = hp.remove_baseline_wander(data, sample_rate)
    return filtered


def zhibiao(filtered: np.ndarray, sample_rate: int) -> None:
    """
    Calculate and visualize ECG signal indicators using HeartPy.

    Args:
        filtered (np.ndarray): Filtered ECG signal.
        sample_rate (int): Sampling rate of the ECG signal (Hz).
    """
    wd, m = hp.process(hp.scale_data(filtered), sample_rate)

    # Plot heart rate and peaks
    plt.figure(figsize=(12, 4))
    hp.plotter(wd, m)

    # Print all computed metrics
    print("\n--- Heart Rate Metrics ---")
    for measure, value in m.items():
        print(f"{measure}: {value:.4f}")

    # Plot Poincaré diagram
    hp.plot_poincare(wd, m)


if __name__ == "__main__":
    # Example usage
    # Replace with your own ECG data
    example_data = np.random.randn(1000)
    sample_rate = 100  # Hz

    filtered_signal = filter_and_visualise(example_data, sample_rate)
    zhibiao(filtered_signal, sample_rate)

