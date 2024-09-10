# import os
#
# def count_wav_files(directory):
#     wav_count = 0
#
#     # 遍历文件夹及其子文件夹
#     for root, dirs, files in os.walk(directory):
#         for file in files:
#             if file.lower().endswith(".wav"):
#                 wav_count += 1
#
#     return wav_count
#
# # 指定要统计的文件夹路径
# folder_path = "dataset/validation/clean_unsegment"
# wav_count = count_wav_files(folder_path)
# print(f"Total .WAV files found: {wav_count}")


##########################################################
# 复制文件夹及其子文件夹中.WAV文件到另一个文件夹
# import os
# import shutil
#
# # 定义源文件夹路径和目标文件夹路径
# source_directory = 'TIMIT/TEST'  # 替换为源文件夹路径
# destination_directory = 'dataset/validation/clean_unsegment'  # 替换为目标文件夹路径
# os.makedirs(destination_directory, exist_ok=True)
# file_count = 0
#
# # 遍历源文件夹及其子文件夹
# for root, dirs, files in os.walk(source_directory):
#     for filename in files:
#         if filename.endswith(".WAV"):
#             # 构建源文件的完整路径
#             source_file_path = os.path.join(root, filename)
#
#             # 获得上一级目录的名称
#             parent_dir1 = os.path.basename(os.path.dirname(source_file_path))
#             # 获取上两级目录的名称
#             parent_dir = os.path.basename(os.path.dirname(os.path.dirname(source_file_path)))
#
#             # 构建目标文件的名称，加上上两级目录的名称
#             destination_filename = f"{parent_dir}_{parent_dir1}_{filename}"
#
#             # 构建目标文件的完整路径
#             destination_file_path = os.path.join(destination_directory, destination_filename)
#
#             # 复制文件
#             shutil.copy(source_file_path, destination_file_path)
#
#             # 更新文件计数
#             file_count += 1
#
# print(f"复制了 {file_count} 个.wav文件到 {destination_directory}")

####################################################################
# 随机选一个文件夹中的一半，移动到另一个文件夹
# 获取源文件夹中的所有.WAV文件
# import os
# import shutil
# import random
#
# # 定义源文件夹路径和目标文件夹路径
# source_directory = 'dataset/validation/clean_unsegment'  # 替换为源文件夹路径
# destination_directory = 'dataset/test/clean_unsegment'  # 替换为目标文件夹路径
# os.makedirs(destination_directory, exist_ok=True)
# wav_files = [file for file in os.listdir(source_directory) if file.endswith(".WAV")]
#
# # 计算要移动的文件数量（一半）
# num_to_move = len(wav_files) // 2
#
# # 随机选择要移动的文件
# files_to_move = random.sample(wav_files, num_to_move)
#
# # 移动选定的文件到目标文件夹
# for filename in files_to_move:
#     source_file_path = os.path.join(source_directory, filename)
#     destination_file_path = os.path.join(destination_directory, filename)
#
#     # 使用shutil.move来移动文件
#     shutil.move(source_file_path, destination_file_path)
#
# print(f"移动了 {num_to_move} 个.WAV文件到 {destination_directory}")
########################################################
# import librosa
# import soundfile
# import config as cfg
#
# speech_dataset = []
# # read wav files
# for addr_speech in noisy_speech_list:
#     noisy_speech, fs = soundfile.read(addr_speech[0])
#     if fs != cfg.fs:
#         noisy_speech = librosa.resample(noisy_speech, fs, cfg.fs)
#     clean_speech, fs = soundfile.read(addr_speech[1])
#     if fs != cfg.fs:
#         clean_speech = librosa.resample(clean_speech, fs, cfg.fs)
#
#     speech_dataset.append([noisy_speech, clean_speech])

#############################################################
# import librosa
#
# # 指定音频文件的路径
# audio_file = 'dataset/test/clean/DR1_MREB0_SX115.WAV'  # 替换为您的音频文件路径
#
# # 使用 librosa 加载音频文件
# audio_data, sample_rate = librosa.load(audio_file)
# audio_length_seconds = librosa.get_duration(y=audio_data, sr=sample_rate)
#
# # 打印音频文件的长度
# print(f"音频文件长度: {audio_length_seconds} 秒")
# # 打印音频数据和采样率
# print(f"音频数据:\n{audio_data}")
# print(f"采样率: {sample_rate} Hz")



######################################################
# import librosa.display
# import matplotlib.pyplot as plt
# import numpy as np
#
# # 读取语音文件（替换为你的语音文件路径）
# audio_path = "dataset/validation/noisy/DR1_FDAC1_SX124_machinegun_0.wav"
# audio_data, sample_rate = librosa.load(audio_path, sr=None)
#
# # 计算幅度谱和相位谱
# stft_result = librosa.stft(audio_data)
# magnitude = np.abs(stft_result)
# phase = np.angle(stft_result)
#
# # 绘制波形图
# plt.figure(figsize=(12, 4))
# librosa.display.waveshow(audio_data, sr=sample_rate)
# plt.title("Waveform")
# plt.xlabel("Time (utils)")
# plt.ylabel("Amplitude")
# plt.tight_layout()
#
# # 绘制幅度谱
# plt.figure(figsize=(12, 4))
# librosa.display.specshow(librosa.amplitude_to_db(magnitude, ref=np.max), y_axis='log', x_axis='time', sr=sample_rate, cmap='jet')
# plt.colorbar(format="%+2.0f dB")
# plt.title("Spectrogram (Amplitude)")
# plt.xlabel("Time (utils)")
# plt.ylabel("Frequency (Hz)")
# plt.tight_layout()
#
# # 绘制相位谱
# plt.figure(figsize=(12, 4))
# librosa.display.specshow(phase, y_axis='log', x_axis='time', sr=sample_rate)
# plt.colorbar()
# plt.title("Phase Spectrogram")
# plt.xlabel("Time (utils)")
# plt.ylabel("Frequency (Hz)")
# plt.tight_layout()
#
# # 显示图形
# plt.show()

#########################################################################
# #文件夹中不足3s的数量
# import os
# import soundfile as sf
# import librosa
#
# # 设置输入目录
# input_directory = 'dataset/train/noise'  # 替换为你的输入目录路径
#
# # 定义目标音频长度为3秒（以样本点数为单位）
# target_length_seconds = 3
#
# # 初始化计数器
# short_audio_count = 0
#
# # 遍历输入目录中的.wav文件
# for filename in os.listdir(input_directory):
#     if filename.endswith(".wav"):
#         # 读取.wav文件
#         file_path = os.path.join(input_directory, filename)
#         audio_data, sample_rate = librosa.load(file_path, sr=None)
#
#         # 计算音频样本的总长度（以秒为单位）
#         audio_duration_seconds = len(audio_data) / sample_rate
#
#         # 检查音频是否小于3秒
#         if audio_duration_seconds < target_length_seconds:
#             short_audio_count += 1
#
# # 输出不满足条件的音频文件数量
# print(f"文件夹中不足{target_length_seconds}秒的音频文件数量: {short_audio_count}")

##############################################################################
# 拼接噪声
# import os
# import soundfile as sf
# import librosa
# import numpy as np
#
# # 设置输入目录和输出文件路径
# input_directory = 'dataset/train/noise_unjoined'  # 替换为你的输入目录路径
# output_file = 'dataset/train/noise/total.wav'  # 替换为你的输出文件路径
#
# # 初始化一个列表来存储所有音频数据
# audio_data_list = []
#
# # 遍历输入目录中的.wav文件
# for filename in os.listdir(input_directory):
#     if filename.endswith(".wav"):
#         # 读取.wav文件
#         file_path = os.path.join(input_directory, filename)
#         audio_data, sample_rate = librosa.load(file_path, sr=None)
#
#         # 将音频数据添加到列表中
#         audio_data_list.append(audio_data)
#
# # 拼接所有音频数据
# concatenated_audio = np.concatenate(audio_data_list)
#
# # 保存拼接后的音频为新的.wav文件
# sf.write(output_file, concatenated_audio, sample_rate)
#
# print(f"拼接完成，并保存为 {output_file}")

###############################
# 查看音频的数据类型int16还是float32
# import librosa
#
# # 读取音频文件
# audio_file = 'dataset/train/clean/DR1_FCJF0_SI1027_segment1.wav'
# audio, sample_rate = librosa.load(audio_file)
#
# # 查看数据类型
# data_type = audio.dtype
# print(f"Audio data type: {data_type}")

################################################
# 计算pesq
# from pesq import pesq
# import librosa
#
# dirty_wavs, sr = librosa.load("dataset/tmp/individualAudio1.wav", sr=None)
# clean_wavs, _ = librosa.load("dataset/tmp/individualAudio.wav", sr=None)
# pesq_score = pesq(sr, clean_wavs, dirty_wavs)
#
# print(pesq_score)

#######################################
##              画图                  ##
#######################################
# import torch
# from torchvision import models
# from torchviz import make_dot
# from models import TaylorSENet, DCCRN, CRN, FullSubNet
# import torch.nn as nn
# import torch.nn.functional as F
#
# model = TaylorSENet()
#
# x = torch.randn(1, 3, 257, 257)
# # x = x.to('cuda')
#
# net_plot = make_dot(model(x), params = dict(model.named_parameters()))
# net_plot.view()

######################################
#               参数量                #
######################################
# import torch.nn as nn
# import torch
# from models import TaylorSENet
#
#
# class ChannelAttentionModule(nn.Module):
#     def __init__(self, channel, ratio=16):
#         super(ChannelAttentionModule, self).__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.max_pool = nn.AdaptiveMaxPool2d(1)
#
#         self.shared_MLP = nn.Sequential(
#             nn.Conv2d(channel, channel // ratio, 1, bias=False),
#             nn.ReLU(),
#             nn.Conv2d(channel // ratio, channel, 1, bias=False)
#         )
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         avgout = self.shared_MLP(self.avg_pool(x))
#         maxout = self.shared_MLP(self.max_pool(x))
#         return self.sigmoid(avgout + maxout)
#
#
# class SpatialAttentionModule(nn.Module):
#     def __init__(self):
#         super(SpatialAttentionModule, self).__init__()
#         self.conv2d = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=7, stride=1, padding=3)
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         avgout = torch.mean(x, dim=1, keepdim=True)
#         maxout, _ = torch.max(x, dim=1, keepdim=True)
#         out = torch.cat([avgout, maxout], dim=1)
#         out = self.sigmoid(self.conv2d(out))
#         return out
#
#
# class CBAM(nn.Module):
#     def __init__(self, channel):
#         super(CBAM, self).__init__()
#         self.channel_attention = ChannelAttentionModule(channel)
#         self.spatial_attention = SpatialAttentionModule()
#
#     def forward(self, x):
#         out = self.channel_attention(x) * x
#         out = self.spatial_attention(out) * out
#         return out
#
#
# def calculate_total_params(our_model):
#     total_parameters = 0
#     for variable in our_model.parameters():
#         shape = variable.size()
#         variable_parameters = 1
#         for dim in shape:
#             variable_parameters *= dim
#         total_parameters += variable_parameters
#
#     return total_parameters
#
#
# cbam = CBAM(channel=64)
#
# model = cbam.to('cuda')
# total_params = calculate_total_params(model)
# print('total params   : %d (%.2f M, %.2f MBytes)\n' %
#       (total_params,
#        total_params / 1000000.0,
#        total_params * 4.0 / 1000000.0))

############################################################################
#                              模型输出,不按照forward                         #
############################################################################
# import torch
# from models import TaylorSENet
# import torch.nn as nn
#
# input_data = torch.randn(1, 48000)
# model = TaylorSENet()
# with torch.no_grad():
#     model.eval()
#     intermediate_output = model(input_data)
#     print(model)
#

####################################################################
#                           checkpoint                             #
####################################################################
# import torch
# from models import TaylorSENet
# import config as cfg
# from torchsummary import summary
#
# model = TaylorSENet()
# job_dir = './models/'
# chkpt_model = 'EXPERIMENT_NUMBER_1.3_TaylorSENet_SDR'  # 'FILE PATH (if you have pretrained model..)'
# chkpt_path = job_dir + chkpt_model + '/chkpt_' + '38' + '.pt'
#
# dir_to_save = job_dir + chkpt_model
#
# checkpoint = torch.load(chkpt_path)
# optim_state = checkpoint['optimizer']
#
# print(optim_state["param_groups"][0]["lr"])


#########################################################
#         适用带有batch的噪声路径输入.查找噪声干净对           #
#########################################################
# def find_pair(noisy_dirs):
#     clean_dirs = []
#     for i in range(len(noisy_dirs)):
#         addrs = noisy_dirs[i]
#         if addrs.endswith(".wav"):
#             addr_noisy = str(addrs)
#             addr_clean = str(addrs).replace('noisy', 'clean')
#             directory, filename = os.path.split(addr_clean)
#             directory = os.path.dirname(directory)
#             name_parts = filename.split('_')
#             # 重新构建新文件名
#             new_filename = f"{name_parts[0]}_{name_parts[1]}_{name_parts[2]}.WAV"
#             # 构建新的文件路径
#             addr_clean = os.path.join(directory, new_filename)
#             clean_dirs.append(addr_clean)
#     return clean_dirs


#########################################################
#               把训练集一部分拿来构建验证集                 #
#########################################################
# import os
# import shutil
# import random
#
#
# def split_data(clean_train_dir, noisy_train_dir, vali_clean, vali_noisy, split_ratio=0.1):
#
#     # 获取训练集中的文件列表
#     clean_files = os.listdir(clean_train_dir)
#     noisy_files = os.listdir(noisy_train_dir)
#
#     # 计算要移动到验证集的文件数量
#     num_files_to_move = int(len(clean_files) * split_ratio)
#
#     # 从干净和带噪语音中随机选择要移动的文件
#     files_to_move = random.sample(clean_files, num_files_to_move)
#
#     # 将相应的带噪语音文件一并移动到验证集文件夹中
#     for file in files_to_move:
#         clean_src = os.path.join(clean_train_dir, file)
#         noisy_src = os.path.join(noisy_train_dir, file)
#         shutil.move(clean_src, os.path.join(vali_clean, file))
#         shutil.move(noisy_src, os.path.join(vali_noisy, file))
#
#     print(f"{num_files_to_move} files moved from training set to validation set.")
#
#
# # 设置路径和比例
#
# clean_train_dir = "dataset/DS_10283_2791/clean_trainset_28spk_wav"
# noisy_train_dir = "dataset/DS_10283_2791/noisy_trainset_28spk_wav"
# validation_clean_dir = "dataset/DS_10283_2791/clean_vali28"
# validation_noisy_dir = "dataset/DS_10283_2791/noisy_vali28"
# split_ratio = 0.1
#
# # 调用函数划分数据
# split_data(clean_train_dir, noisy_train_dir, validation_clean_dir,validation_noisy_dir, split_ratio)

# #########################################################
# #               计算pesq和stoi                 #
# #########################################################
# import librosa
# # import numpy
# # import ctypes
# # from tools_for_estimate import cal_pesq, pesq_mos
# # path1 = 'dataset/DS_10283_2791/noisy_vali28/p226_005.wav'
# # path2 = 'dataset/DS_10283_2791/clean_vali28/p226_005.wav'
# # wav1, _ = librosa.load(path1, sr=16000)
# # clean_wav1, _ = librosa.load(path2, sr=16000)
# # # wav1 = torch.from_numpy(wav1)
# # # clean_wav1 = torch.from_numpy(clean_wav1)
# # # wav1 = wav1.cpu().detach().numpy()
# # # clean_wav1 = clean_wav1.cpu().detach().numpy()
# #
# # wav1 = numpy.expand_dims(wav1, axis=0)
# # clean_wav1 = numpy.expand_dims(clean_wav1, axis=0)
# # c = numpy.sqrt(len(wav1) / numpy.sum(wav1 ** 2.0))
# # inputs = wav1 * c
# # targets = clean_wav1 * c
# # print(pesq_mos(wav1, clean_wav1))
# # print(cal_pesq(wav1, clean_wav1))
# # print(pesq_mos(inputs, targets))
# # print(cal_pesq(inputs, targets))
#
# #########################################################
# #                分段计算推理并计算指标，弃用                #
# #########################################################
# # def enhance_one_track(num, audio):
# #     total_out_list = []
# #     for i in range(num):
# #         start_sample = int(i * cfg.fs * target_length_seconds)
# #         end_sample = int((i + 1) * cfg.fs * target_length_seconds)
# #         segment = audio[:, start_sample:min(end_sample, len(audio[0]))]# 分段
# #         if len(segment[0]) < int(cfg.fs * target_length_seconds):
# #             padding_length = cfg.fs * target_length_seconds - len(segment[0])
# #             segment = F.pad(segment, (0, padding_length), 'constant', 0)
# #             # 第一个数字表示第一维（axis=0）不填充，后面的两个数字分别表示第二维（axis=1）的前后填充数量
# #         # 放到GPU
# #         segment = segment.float().to(DEVICE)
# #         c = torch.sqrt(len(segment[0]) / torch.sum(segment[0] ** 2.0))
# #         segment = segment * c
# #         model.eval()
# #         with torch.no_grad():
# #             output_seg = model(segment)
# #         output_seg = output_seg / c
# #         total_out_list.append(output_seg)
# #     total_out = concatenate(total_out_list)
# #     return total_out  # total_target没必要返回
# #
# #
# # def concatenate(list_tf):
# #     wavlist = []
# #     # print(len(list_tf))
# #     for out in list_tf:
# #         out = out.permute(0, 3, 2, 1)
# #         batch_spec_mag, batch_spec_phase = torch.norm(out, dim=-1) ** 2.0, \
# #             torch.atan2(out[..., -1], out[..., 0])
# #         out = torch.stack((batch_spec_mag * torch.cos(batch_spec_phase),
# #                            batch_spec_mag * torch.sin(batch_spec_phase)), dim=-1)
# #         outputs_wavseg = torch.istft(
# #             out,
# #             n_fft=cfg.fft_len,
# #             hop_length=cfg.win_inc,
# #             win_length=cfg.win_len,
# #             window=torch.hann_window(cfg.win_len).to(DEVICE))
# #         wavlist.append(outputs_wavseg)
# #     total_wav = torch.cat(wavlist, dim=1)
# #     return total_wav
# #########################################################
# #                计算初始噪声指标                           #
# #######################################################
# import torch
# # import soundfile as sf
# # import librosa
# # import os
# # import numpy as np
# # from utils.compute_metrics import compute_metrics
# #
# #
# # def addr2wav(addr):
# #     wav, fs = sf.read(addr)
# #     wav = librosa.resample(wav, orig_sr=fs, target_sr=16000)
# #     return wav
# #
# #
# # directory = 'dataset/DS_10283_2791/noisy_testset_wav'
# # metrics_total = np.zeros(6)
# #
# # for filename in os.listdir(directory):
# #     # 检查文件扩展名是否为 .wav
# #     if filename.endswith('.wav'):
# #         # 构造完整的文件路径
# #         file_path = os.path.join(directory, filename)
# #         # 使用librosa加载音频文件
# #         inputs = addr2wav(file_path)
# #         targets = addr2wav(file_path.replace("noisy", "clean"))
# #         metrics = compute_metrics(targets, inputs, 16000, 0)
# #         metrics = np.array(metrics)
# #         metrics_total += metrics
# #
# # metrics_avg = metrics_total / 824
# # print('pesq: ', metrics_avg[0], 'csig: ', metrics_avg[1], 'cbak: ', metrics_avg[2],
# #       'covl: ', metrics_avg[3], 'ssnr: ', metrics_avg[4], 'stoi: ', metrics_avg[5])
#
#
# import numpy as np
# import matplotlib.pyplot as plt
# import librosa
# import librosa.display
#
# # 生成一个示例信号
# x, sr = librosa.load('../dataset/DS_10283_2791/clean_test/p232_001.wav')
#
# # 计算短时傅里叶变换（STFT）
# D = np.abs(librosa.stft(x))
#
# # 将幅度转换为分贝
# S_db = librosa.amplitude_to_db(D, ref=np.max)
#
# # 创建频谱图
# plt.figure()
# librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='log', cmap='jet')
#
# # 设置颜色条
# plt.colorbar(format='%+2.0f dB')
#
# # 设置坐标轴标签
# plt.xlabel('Time (s)')
# plt.ylabel('Frequency (Hz)')
#
# # 设置标题
# plt.title('Spectrogram (dB)')
#
# # 显示图像
# plt.show()
