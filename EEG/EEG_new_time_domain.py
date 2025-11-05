"""
EEG Signal Analysis Toolkit
===========================

This module provides EEG signal analysis functions including:
- Bandpass and lowpass filtering
- Power spectral density calculation
- Approximate Entropy (ApEn)
- Sample Entropy (SampEn)
- Band power ratios (δ, θ, α, β, γ)

Author: weidongli
Date: 2025-11-05
"""

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.fft import fft, fftfreq
from scipy.spatial import KDTree
import matplotlib.font_manager as fm


# ==========================
# Font setup (for Chinese labels)
# ==========================
font_path = "C:\\Windows\\Fonts\\simhei.ttf"  # 黑体字体路径
my_font = fm.FontProperties(fname=font_path, size=12)


# ==========================
# 1. Filtering functions
# ==========================

def butter_bandpass(lowcut: float, highcut: float, fs: int, order: int = 2):
    """
    Create a Butterworth bandpass filter.
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a


def butter_lowpass(cutoff: float, fs: int, order: int = 2):
    """
    Create a Butterworth lowpass filter.
    """
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return b, a


def bandpass_filter(data: np.ndarray, lowcut: float, highcut: float, fs: int, order: int = 2):
    """
    Apply Butterworth bandpass filter to signal.
    """
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    return filtfilt(b, a, data)


# ==========================
# 2. Entropy functions
# ==========================

def ApEn(U: np.ndarray, m: int, r: float) -> float:
    """
    Approximate Entropy (ApEn)
    """
    N = len(U)

    def _phi(m):
        x = np.array([U[i:i + m] for i in range(N - m + 1)])
        tree = KDTree(x)
        C = np.array([len(tree.query_ball_point(x_i, r)) for x_i in x])
        return (N - m + 1.0) ** -1 * np.sum(np.log(C / (N - m + 1.0)))

    return abs(_phi(m + 1) - _phi(m))


def SampEn(U: np.ndarray, m: int, r: float) -> float:
    """
    Sample Entropy (SampEn)
    """
    N = len(U)

    def _phi(m):
        x = np.array([U[i:i + m] for i in range(N - m + 1)])
        tree = KDTree(x)
        B = np.array([(len(tree.query_ball_point(x_i, r)) - 1.0) / (N - m) for x_i in x])
        return (N - m + 1.0) ** -1 * np.sum(B)

    return -np.log(_phi(m + 1) / _phi(m))


# ==========================
# 3. EEG feature extraction
# ==========================

def calculate_eeg_features(signal: np.ndarray, fs: int = 512) -> dict:
    """
    Calculate EEG band power and entropy features.

    Parameters:
        signal: EEG signal array
        fs: Sampling frequency (Hz)

    Returns:
        Dictionary of computed EEG features
    """
    std = np.std(signal)
    r = 0.2 * std

    apen = ApEn(signal, 2, r)
    sampen = SampEn(signal, 2, r)

    N = len(signal)
    T = 1.0 / fs
    yf = fft(signal)
    xf = fftfreq(N, T)[:N // 2]
    power = np.abs(yf[:N // 2]) ** 2

    def band_power(f_low, f_high):
        mask = (xf >= f_low) & (xf < f_high)
        return np.sum(power[mask])

    TP_δ = band_power(0.5, 3.5)
    TP_θ = band_power(3.5, 8)
    TP_α = band_power(8, 13)
    TP_β = band_power(13, 30)
    TP_γ = band_power(31, 45)
    TP_all = TP_δ + TP_θ + TP_α + TP_β + TP_γ

    return {
        "Total Power": round(TP_all, 2),
        "Delta Power": round(TP_δ, 2),
        "Theta Power": round(TP_θ, 2),
        "Alpha Power": round(TP_α, 2),
        "Beta Power": round(TP_β, 2),
        "Gamma Power": round(TP_γ, 2),
        "ApEn": apen,
        "SampEn": sampen,
    }


# ==========================
# 4. Example usage
# ==========================

if __name__ == "__main__":
    # Generate simulated EEG data for demo
    fs = 512
    t = np.linspace(0, 5, fs * 5)
    test_signal = np.sin(2 * np.pi * 10 * t) + 0.5 * np.random.randn(len(t))

    features = calculate_eeg_features(test_signal, fs)

    print("EEG Feature Summary:")
    for k, v in features.items():
        print(f"{k}: {v}")
