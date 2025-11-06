"""
Breathing Rate Analysis from EDF Respiratory Signal
---------------------------------------------------

This script reads respiratory signals (e.g., RIP Thorax) from an EDF file,
applies bandpass filtering, and computes the breathing rate (BR) using
the AMPD (Automatic Multiscale Peak Detection) algorithm.

Author: weidongli
Date: 2025-11-05
Repository: https://github.com/<your_username>/<repo_name>
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
import statistics


# ============================================================
# 滤波模块
# ============================================================
def butter_bandpass(lowcut: float, highcut: float, fs: int, order: int = 2):
    """创建巴特沃斯带通滤波器"""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


def bandpass_filter(data: np.ndarray, lowcut: float, highcut: float, fs: int, order: int = 2):
    """应用带通滤波器"""
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data)
    return y


# ============================================================
# AMPD 峰值检测算法
# ============================================================
def AMPD(data: np.ndarray) -> np.ndarray:
    """
    Automatic Multiscale Peak Detection algorithm.
    输入: 一维信号
    输出: 波峰索引数组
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


# ============================================================
# 呼吸率计算模块
# ============================================================
def calculate_BR(flow_signal: np.ndarray, fs: int = 512) -> int:
    """
    计算平均呼吸率（Breathing Rate, 次/分钟）

    参数:
        flow_signal : ndarray
            呼吸信号数据
        fs : int
            采样率 (默认 512 Hz)

    返回:
        int : 平均呼吸率
    """
    # 中心化信号
    flow_signal = flow_signal - np.mean(flow_signal)
    flow_signal = flow_signal[5 * fs : 60 * fs + 5 * fs]
    flow_signal = flow_signal - np.mean(flow_signal)

    # 带通滤波（典型呼吸频率 0.14~0.42 Hz）
    flow_signal = bandpass_filter(flow_signal, lowcut=0.14, highcut=0.42, fs=fs, order=2)

    def detect_br(y: np.ndarray) -> float:
        """检测单段信号的呼吸率"""
        peaks = AMPD(y)

        if len(peaks) >= 2:
            zero_crossings = np.sum(np.diff(np.sign(y[peaks[0]:peaks[-1]])) != 0) // 2
        else:
            zero_crossings = 0

        if zero_crossings > 1:
            rate = 60 / ((peaks[-1] - peaks[0]) / fs) * zero_crossings
        else:
            peaks, _ = find_peaks(y)
            if len(peaks) < 2:
                return 0
            rate = 60 / ((peaks[-1] - peaks[0]) / fs) * (len(peaks) - 1)

        return rate

    # 分段计算（每段 20 秒）
    segment_rates = []
    for j in range(9):
        start = j * 5 * fs
        end = start + 20 * fs
        segment = flow_signal[start:end]
        br = detect_br(segment)
        segment_rates.append(br)

    avg_br = round(sum(segment_rates) / len(segment_rates))
    print(f"平均呼吸率: {avg_br} 次/分钟")
    return avg_br


# ============================================================
# 示例使用
# ============================================================
if __name__ == "__main__":
    # 示例：使用 EDF 文件读取信号（请根据实际路径修改）
    # edf_file = "path/to/ZH03.edf"
    # raw = mne.io.read_raw_edf(edf_file, preload=True)
    # idx = raw.ch_names.index("RIP Thorax")
    # signal, _ = raw[idx, :]
    # flow_signal = signal[0]

    # 临时模拟信号（用于测试）
    t = np.linspace(0, 60, 60 * 512)
    flow_signal = np.sin(2 * np.pi * 0.25 * t) + 0.05 * np.random.randn(len(t))

    calculate_BR(flow_signal)
