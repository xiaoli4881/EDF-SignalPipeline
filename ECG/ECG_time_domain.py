"""
ECG Signal Analysis and HRV Feature Extraction
----------------------------------------------
This script processes ECG signals, performs filtering, resampling,
and HRV computation using the HeartPy library.

Function:
    caculate_ECG(flow_th_signal1)

Returns:
    A formatted string containing HRV metrics and frequency-domain powers.

Author: weidongli
Date: 2025-11-06
Repository: https://github.com/xiaoli4881/EDF-SignalPipeline
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.signal import butter, filtfilt, resample
from scipy.fft import fft, fftfreq
import heartpy as hp

# 自动创建图像输出文件夹
os.makedirs("signal_result", exist_ok=True)

# 设置中文字体（适用于Windows）
font_path = 'C:\\Windows\\Fonts\\simhei.ttf'
my_font = fm.FontProperties(fname=font_path, size=12)


# -------------------------------
# 绘图函数
# -------------------------------
def picshow(signal, name):
    """绘制信号并保存图像"""
    plt.figure(figsize=(10, 3))
    plt.plot(range(len(signal)), signal)
    plt.title(f'{name}', fontproperties=my_font)
    plt.xlabel('Time (samples)', fontproperties=my_font)
    plt.ylabel('Amplitude', fontproperties=my_font)
    plt.tight_layout()
    plt.savefig(f"signal_result/{name}.png")
    plt.close()


def picshow2(signal, name, idx):
    """绘制信号及峰值点并保存图像"""
    plt.figure(figsize=(10, 3))
    plt.plot(range(len(signal)), signal)
    plt.plot(idx, signal[idx], 'ro', markersize=4)
    plt.title(f'{name}', fontproperties=my_font)
    plt.xlabel('Time (samples)', fontproperties=my_font)
    plt.ylabel('Amplitude', fontproperties=my_font)
    plt.tight_layout()
    plt.savefig(f"signal_result/{name}.png")
    plt.close()


# -------------------------------
# 滤波器函数
# -------------------------------
def butter_bandpass(lowcut, highcut, fs, order=2):
    """创建巴特沃斯带通滤波器"""
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return b, a


def butter_lowpass(cutoff, fs, order=2):
    """创建巴特沃斯低通滤波器"""
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype='low')
    return b, a


def bandpass_filter(data, lowcut, highcut, fs, order=2):
    """应用带通滤波"""
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    return filtfilt(b, a, data)


# -------------------------------
# ECG信号处理主函数（名称固定）
# -------------------------------
def caculate_ECG(flow_th_signal1):
    """
    计算ECG信号的HRV特征与频域功率
    """
    # 采样率（Hz）
    fs = 512

    # 带通滤波（去除低频漂移与高频噪声）
    filtered = bandpass_filter(flow_th_signal1, 1, 1.7, fs)
    picshow(filtered, "Bandpass_filtered_signal")

    # 重采样（提高峰值检测精度）
    resampled_signal = resample(filtered, len(filtered) * 5)

    # HRV分析
    wd, m = hp.process(hp.scale_data(filtered), fs)
    picshow2(filtered, "R_peak_detection", wd["peaklist"])

    # 输出基础HRV指标
    print("======== HRV TIME-DOMAIN FEATURES ========")
    for measure in m.keys():
        print(f"{measure}: {m[measure]:.4f}")

    # -------------------------------
    # 频域分析（功率谱计算）
    # -------------------------------
    print("\n======== FREQUENCY-DOMAIN ANALYSIS ========")
    N = len(filtered)
    yf = fft(filtered)
    xf = fftfreq(N, 1.0 / fs)[:N // 2]
    power = np.abs(yf[:N // 2]) ** 2

    # 计算不同频段功率
    def calc_power(fmin, fmax):
        mask = (xf >= fmin) & (xf <= fmax)
        return np.sum(power[mask])

    TP = calc_power(0.01, 0.4)
    LFP = calc_power(0.04, 0.15)
    HFP = calc_power(0.15, 0.4)

    LF_percentage = LFP / TP * 100
    HF_percentage = HFP / TP * 100
    lf_hf_ratio = LFP / HFP

    print(f"0.01–0.4 Hz (TP): {TP:.4f}")
    print(f"0.04–0.15 Hz (LFP): {LFP:.4f}")
    print(f"0.15–0.4 Hz (HFP): {HFP:.4f}")
    print(f"LF%: {LF_percentage:.2f}%")
    print(f"HF%: {HF_percentage:.2f}%")
    print(f"LF/HF Ratio: {lf_hf_ratio:.3f}")

    # 返回结果字符串
    result = (
        f"心率BPM:{m['bpm']:.2f} "
        f"SDNN:{m['sdnn']:.2f} "
        f"RMSSD:{m['rmssd']:.2f} "
        f"SDSD:{m['sdsd']:.2f} "
        f"PNN50:{m['pnn50']:.2f} "
        f"TP:{TP:.4f} "
        f"HF%:{HF_percentage:.2f} "
        f"LF%:{LF_percentage:.2f} "
        f"LF/HF:{lf_hf_ratio:.2f} "
        + "*" * 5
    )

    return result


# -------------------------------
# Example usage
# -------------------------------
if __name__ == "__main__":
    # 示例：生成模拟ECG信号进行测试
    t = np.linspace(0, 10, 5120)  # 10秒，采样率512Hz
    fake_ecg = np.sin(2 * np.pi * 1.2 * t) + 0.05 * np.random.randn(len(t))
    print(caculate_ECG(fake_ecg))

