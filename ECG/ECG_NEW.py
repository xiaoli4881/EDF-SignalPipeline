import os
import numpy as np
import pandas as pd
import mne
from scipy.signal import iirnotch, butter, filtfilt
from datetime import datetime
from ECG_time_domain import caculate_ECG  # ⚠️ 保留不变
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties

# ==================== 基础设置 ====================
font_path = 'C:\\Windows\\Fonts\\simhei.ttf'
prop = FontProperties(fname=font_path, size=14)

file_path = r"H:\智能靠背1.2\PSG"
output_dir = "signal_result"
os.makedirs(output_dir, exist_ok=True)

result_file = "ECG.txt"

# ==================== 滤波函数 ====================
def filter_ecg(data, fs):
    """陷波 + 带通 + 中心化"""
    try:
        # 50Hz陷波
        b, a = iirnotch(50, 30, fs)
        data = filtfilt(b, a, data)

        # 0.5–45Hz带通滤波
        lowcut, highcut = 0.5, 45
        b, a = butter(2, [lowcut / (fs / 2), highcut / (fs / 2)], btype='band')
        data = filtfilt(b, a, data)

        # 去均值中心化
        return data - np.mean(data)
    except Exception as e:
        print(f"[滤波错误] {e}")
        return data

# ==================== 信号分段函数 ====================
def segment_signal(signal, fs, start_sec, duration=60):
    """从信号中截取指定时间段（单位秒）"""
    start = int(start_sec * fs)
    end = int((start_sec + duration) * fs)
    if end > len(signal):
        end = len(signal)
    return signal[start:end]

# ==================== 时间差计算函数 ====================
def seconds_from_start(start_time, event_time_str):
    """计算事件时间与测量起始时间的秒差"""
    try:
        event_time = datetime.strptime(event_time_str[:19], '%Y-%m-%d %H:%M:%S')
        return (event_time - start_time).total_seconds()
    except Exception:
        print(f"[时间解析错误]：{event_time_str}")
        return 0

# ==================== 主处理逻辑 ====================
def process_subject(subject_dir):
    try:
        # 找文件
        xlsx_files = [f for f in os.listdir(subject_dir) if f.endswith('.xlsx')]
        edf_files = [f for f in os.listdir(subject_dir) if f.endswith('.edf')]
        if not xlsx_files or not edf_files:
            print(f"[跳过] {subject_dir} 缺少必要文件")
            return

        xlsx_path = os.path.join(subject_dir, xlsx_files[0])
        edf_path = os.path.join(subject_dir, edf_files[0])
        df = pd.read_excel(xlsx_path)

        raw = mne.io.read_raw_edf(edf_path, preload=True)
        fs = int(raw.info['sfreq'])
        start_time = raw.info['meas_date']
        ecg_data = raw['ECG'][0][0]
        ecg_filtered = filter_ecg(ecg_data, fs)

        name = os.path.basename(subject_dir)
        print(f"▶ 处理受试者：{name}")

        # 四个阶段
        for i in range(4):
            try:
                label = str(df["Marker"][3 + 4 * i])
                video_t = str(df["Time"][4 + 4 * i])
                sleep_t = str(df["Time"][5 + 4 * i])

                v_sec = seconds_from_start(start_time, video_t)
                s_sec = seconds_from_start(start_time, sleep_t)
                r_sec = s_sec + 60 * 8 + 30

                # 提取各阶段信号
                seg_video = segment_signal(ecg_filtered, fs, v_sec)
                seg_sleep = [segment_signal(ecg_filtered, fs, s_sec + 60 * j) for j in range(8)]
                seg_rest = segment_signal(ecg_filtered, fs, r_sec)

                # 调用原函数 caculate_ECG
                video_peaks = caculate_ECG(seg_video)
                sleep_peaks = [caculate_ECG(seg) for seg in seg_sleep]
                rest_peaks = caculate_ECG(seg_rest)

                # 汇总并写入文件
                q = f"{name} {label} {video_peaks} " + " ".join(map(str, sleep_peaks)) + f" {rest_peaks}\n"
                with open(result_file, "a+", encoding="utf-8") as f:
                    f.write(q)

                print(f"  阶段 {i + 1}: {label} ✅ 完成")

            except Exception as e:
                print(f"[阶段错误] {name} - {i}: {e}")

    except Exception as e:
        print(f"[处理错误] {subject_dir}: {e}")

# ==================== 主入口 ====================
if __name__ == "__main__":
    subjects = [os.path.join(file_path, f) for f in os.listdir(file_path) if os.path.isdir(os.path.join(file_path, f))]
    for subject in subjects:
        process_subject(subject)
    print("\n🎯 ECG 数据分析完成，结果已保存至 ECG.txt")
