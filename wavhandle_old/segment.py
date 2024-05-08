'''
转换成16000Hz的音频，并切割成3s，不足3s的补零，不是3s整数倍的最后一段往前补到3s
必须要清除文件夹中的内容
'''
import os
import soundfile as sf
import librosa
import numpy as np

# 设置输入目录和输出目录
input_directory = 'dataset/validation/clean_unsegment'  # 替换为你的输入目录路径
output_directory = 'dataset/validation/clean'  # 替换为你的输出目录路径

# 确保输出目录存在
os.makedirs(output_directory, exist_ok=True)

# 定义目标采样率和目标长度
target_sample_rate = 16000
target_length_seconds = 3

# 遍历输入目录中的.wav文件
for filename in os.listdir(input_directory):
    if filename.endswith(".WAV"):
        # 读取.wav文件
        file_path = os.path.join(input_directory, filename)
        audio_data, sample_rate = librosa.load(file_path, sr=target_sample_rate)    # 加载同时会重采样,不写默认22050,一定要写None!

        # # 1. 重采样
        # if sample_rate != target_sample_rate:
        #     audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=target_sample_rate)

        # 2. 补零
        if len(audio_data) < target_sample_rate * target_length_seconds:
            padding_length = target_sample_rate * target_length_seconds - len(audio_data)
            audio_data = np.pad(audio_data, (0, padding_length), 'constant')

            # 保存补零后的音频为新文件
            padded_filename = os.path.splitext(filename)[0] + "_padded.wav"
            padded_file_path = os.path.join(output_directory, padded_filename)
            sf.write(padded_file_path, audio_data, target_sample_rate)

        # 3. 切割成几段3秒的音频
        else:
            audio_length = len(audio_data)
            num_segments = audio_length // (target_sample_rate * target_length_seconds)

            for i in range(num_segments):
                start_idx = i * target_sample_rate * target_length_seconds
                end_idx = (i + 1) * target_sample_rate * target_length_seconds
                segment = audio_data[start_idx:end_idx]

                # 保存切割后的音频为新文件
                segment_filename = os.path.splitext(filename)[0] + f"_segment{i}.wav"
                segment_file_path = os.path.join(output_directory, segment_filename)
                sf.write(segment_file_path, segment, target_sample_rate)

            # 处理最后一段不足3秒的情况
            remainder = audio_length % (target_sample_rate * target_length_seconds)
            if remainder > 0:
                last_segment = audio_data[-target_sample_rate * target_length_seconds:]
                last_segment_filename = os.path.splitext(filename)[0] + f"_segment{num_segments}.wav"
                last_segment_file_path = os.path.join(output_directory, last_segment_filename)
                sf.write(last_segment_file_path, last_segment, target_sample_rate)
