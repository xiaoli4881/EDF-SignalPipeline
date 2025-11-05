"""
EEG Signal Analysis from EDF Files (Single Mode)
------------------------------------------------
This script processes EEG signals from EDF files for a single mode only.
It performs ICA-based artifact removal, bandpass and lowpass filtering,
and computes EEG time-domain and frequency-domain metrics.

Author: weidongli
Date: 2025-11-05
Repository: https://github.com/weidongli/EEG_analysis
"""

import os
from datetime import datetime
import numpy as np
import pandas as pd
import mne
from mne.preprocessing import ICA, create_eog_epochs
from scipy.signal import butter, filtfilt
from matplotlib.font_manager import FontProperties
from EEG_new_time_domain import caculate_EEG


# ==============================
# 配置区
# ==============================
FONT_PATH = "SimHei.ttf"  # 中文字体路径
DATA_PATH = "/keeson/code/lwd/Intelligent_Backrest_2.0/PSG"
RESULT_FILE = "results/EEG_single_mode.txt"

os.makedirs("results", exist_ok=True)
prop = FontProperties(fname=FONT_PATH, size=16)


# ==============================
# 滤波函数
# ==============================
def butter_bandpass(lowcut, highcut, fs, order=2):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return b, a


def butter_lowpass(cutoff, fs, order=2):
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype='low')
    return b, a


def bandpass_filter(data, lowcut, highcut, fs, order=2):
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    return filtfilt(b, a, data)


def lowpass_filter(data, cutoff, fs, order=2):
    b, a = butter_lowpass(cutoff, fs, order)
    return filtfilt(b, a, data)


# ==============================
# 时间转换函数
# ==============================
def second_compute(time_delta):
    """Convert datetime.timedelta or HH:MM:SS string to seconds."""
    if isinstance(time_delta, datetime):
        return time_delta.hour * 3600 + time_delta.minute * 60 + time_delta.second
    return time_delta.seconds


# ==============================
# EEG计算函数（单模式）
# ==============================
def compute_eeg_segment(flow1, flow2, start_time, base_time, sleep_start_time):
    """
    Compute EEG metrics for 1 mode only.
    Includes 1 min before and 8 min after the start time.
    """
    def segment_calc(start_s, offset_min):
        s = int((start_s + 60 * offset_min) * 512)
        e = int((start_s + 60 * (offset_min + 1)) * 512)
        return caculate_EEG(flow1[s:e], flow2[s:e])

    s_v = second_compute(datetime.strptime(sleep_start_time[:19], '%Y-%m-%d %H:%M:%S') - base_time)

    # 1 分钟前
    apx = segment_calc(s_v, 0)

    # 入睡后 8 分钟
    time3 = datetime.strptime(sleep_start_time[:19], '%Y-%m-%d %H:%M:%S')
    s_s = second_compute(time3 - base_time)
    segments = [segment_calc(s_s, i) for i in range(8)]

    # 入睡后 8.5 分钟
    s_r = s_s + 60 * 8 + 30
    cpx = caculate_EEG(flow1[int(s_r * 512):int((s_r + 60) * 512)], flow2[int(s_r * 512):int((s_r + 60) * 512)])

    return (apx, *segments, cpx)


# ==============================
# 主处理函数（单模式）
# ==============================
def process_eeg_folder_single_mode(folder_path):
    """Process each subject's first mode only."""
    for subject in os.listdir(folder_path):
        subject_path = os.path.join(folder_path, subject)
        if not os.path.isdir(subject_path):
            continue

        print(f"\n🧩 Processing subject: {subject}")
        excel_file = next((f for f in os.listdir(subject_path) if f.endswith('.xlsx')), None)
        edf_file = next((f for f in os.listdir(subject_path) if f.endswith('.edf')), None)
        if not (excel_file and edf_file):
            print(f"⚠️ Missing files in {subject_path}")
            continue

        # 读取Excel数据，只取第一个模式
        df = pd.read_excel(os.path.join(subject_path, excel_file))
        video_start_time = str(df["Time"][4])
        sleep_start_time = str(df["Time"][5])
        mode_label = str(df["Marker"][3])

        raw = mne.io.read_raw_edf(os.path.join(subject_path, edf_file), preload=True)
        raw1 = raw.copy()

        # 设置EOG通道类型
        eog_channels = ['E1:M2', 'E2:M2', 'E1', 'E2', 'Chin 1', 'Chin 2']
        for ch in eog_channels:
            if ch in raw.ch_names:
                raw.set_channel_types({ch: 'eog'})
        raw.pick_types(eeg=True, eog=True)

        # ICA去伪迹
        for n_comp in [33, 30, 25]:
            ica = ICA(n_components=n_comp, max_iter="auto", random_state=97)
            ica.fit(raw)
            eog_epochs = create_eog_epochs(raw, ch_name=eog_channels)
            eog_inds, _ = ica.find_bads_eog(eog_epochs)
            ica.exclude = eog_inds
            ica.apply(raw)
            raw.set_eeg_reference(ref_channels='average')
            raw.filter(l_freq=0.5, h_freq=45)

        # 选取脑电通道
        channels = ['F3:M2', 'F4:M1', 'C3:M2', 'C4:M1', 'O1:M2', 'O2:M1']
        indices = [raw.ch_names.index(ch) for ch in channels]
        signals = [raw[i, :][0][0] for i in indices]
        signals_ref = [raw1[i, :][0][0] for i in indices]

        base_time = datetime.strptime(str(raw.info['meas_date'])[:-6], '%Y-%m-%d %H:%M:%S')
        fs = 512
        lowcut, highcut, order = 0.5, 45, 2

        # 滤波
        filtered = [lowpass_filter(bandpass_filter(sig, lowcut, highcut, fs, order), 50, fs, order)
                    for sig in signals]
        filtered_ref = [lowpass_filter(bandpass_filter(sig, lowcut, highcut, fs, order), 50, fs, order)
                        for sig in signals_ref]

        print(f"🔹 Mode: {mode_label}")
        results = []
        for ch in range(6):
            res = compute_eeg_segment(filtered[ch], filtered_ref[ch],
                                      video_start_time, base_time, sleep_start_time)
            results.append(res)

        # 写入文件
        with open(RESULT_FILE, "a+", encoding="utf-8") as f:
            for ch_idx, ch_result in enumerate(results, start=1):
                values = " ".join(map(str, ch_result))
                f.write(f"通道{ch_idx}：{subject} {mode_label} {values}\n")
        print(f"✅ Saved EEG results for {subject} - {mode_label}")


# ==============================
# 主执行入口
# ==============================
if __name__ == "__main__":
    process_eeg_folder_single_mode(DATA_PATH)
    print("\n🎯 All single-mode EEG data processed successfully.")
