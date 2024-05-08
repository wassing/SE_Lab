import librosa
import torch
from tools_for_estimate import cal_pesq, cal_stoi
import numpy as np
import config as cfg
import os
from models import TaylorSENet
import math


###############################################################################
#                        Helper function definition                           #
###############################################################################

# Calculate the size of total network.
def calculate_total_params(our_model):
    total_parameters = 0
    for variable in our_model.parameters():
        shape = variable.size()
        variable_parameters = 1
        for dim in shape:
            variable_parameters *= dim
        total_parameters += variable_parameters

    return total_parameters


###############################################################################
#                                    find                                     #
###############################################################################
def find_pair(noisy_dirs):
    if noisy_dirs.endswith(".wav"):
        addr_clean = str(noisy_dirs).replace('noisy', 'clean')
        directory, filename = os.path.split(addr_clean)
        directory = os.path.dirname(directory)
        name_parts = filename.split('_')
        # 重新构建新文件名
        new_filename = f"{name_parts[0]}_{name_parts[1]}_{name_parts[2]}.WAV"
        # 构建新的文件路径
        addr_clean = os.path.join(directory, new_filename)
    return addr_clean


###############################################################################
#                                    Test                                     #
###############################################################################
def enhance_one_track(num, audio, target):
    total_out_list = []
    total_tar_list = []
    for i in range(num + 1):    #num+1????
        start_sample = int(i * target_sample_rate * target_length_seconds)
        end_sample = int((i + 1) * target_sample_rate * target_length_seconds)
        segment = audio[start_sample:min(end_sample, len(audio))]  # 分段
        targets_seg = target[start_sample:min(end_sample, len(target))]
        if len(segment) < int(target_sample_rate * target_length_seconds):
            padding_length = target_sample_rate * target_length_seconds - len(segment)
            segment = np.pad(segment, (0, padding_length), 'constant')
            targets_seg = np.pad(targets_seg, (0, padding_length), 'constant')
        # 放到GPU
        segment = torch.tensor(segment)
        targets_seg = torch.tensor(targets_seg)  #
        segment = segment.unsqueeze(0)
        targets_seg = targets_seg.unsqueeze(0)  #
        segment = segment.float().to(DEVICE)
        targets_seg = targets_seg.float().to(DEVICE)  #
        model.eval()
        with torch.no_grad():
            output_seg = model(segment)
        total_out_list.append(output_seg)
        total_tar_list.append(targets_seg)  #
    total_out = concatenate(total_out_list)
    total_target = torch.cat(total_tar_list, dim=1)  #

    return total_out, total_target  #


def concatenate(list_tf):
    wavlist = []
    # print(len(list_tf))
    for out in list_tf:
        out = out.permute(0, 3, 2, 1)
        batch_spec_mag, batch_spec_phase = torch.norm(out, dim=-1) ** 2.0, \
            torch.atan2(out[..., -1], out[..., 0])
        out = torch.stack((batch_spec_mag * torch.cos(batch_spec_phase),
                           batch_spec_mag * torch.sin(batch_spec_phase)), dim=-1)
        outputs_wavseg = torch.istft(
            out,
            n_fft=cfg.fft_len,
            hop_length=cfg.win_inc,
            win_length=cfg.win_len,
            window=torch.hann_window(cfg.win_len).to(DEVICE))
        # print(outputs_wavseg.shape)
        wavlist.append(outputs_wavseg)
    total_wav = torch.cat(wavlist, dim=1)
    # print(total_wav.shape)
    return total_wav


# Set device
DEVICE = torch.device("cuda")
# Set model
model = TaylorSENet().to(DEVICE)

###############################################################################
#                        Set a log file to store progress.                    #
#               Set a hps file to store hyper-parameters information.         #
###############################################################################
# Set a log file to store progress.
job_dir = '../models/'
logs_dir = '../logs/'
chkpt_model = 'EXPERIMENT_NUMBER_1.5_TaylorSENet_SDR'
dir_to_save = job_dir + chkpt_model
dir_to_logs = logs_dir + chkpt_model
chkpt = str("opt")
chkpt_path = job_dir + chkpt_model + '/chkpt_' + chkpt + '.pt'
checkpoint = torch.load(chkpt_path)
model.load_state_dict(checkpoint['model'])

# Set a hps file to store hyper-parameters information.
hps_fname = str(dir_to_save + '/hp_str.txt')
fp_h = open(hps_fname, 'w')

with open('../config.py', 'r') as f:
    hp_str = ''.join(f.readlines())
fp_h.write(hp_str)
fp_h.close()

print('Starting test run')
target_sample_rate = 16000
target_length_seconds = 3
input_directory = 'dataset/test/noisy'
output_directory = 'dataset/test/enhance_wav'
categories = os.listdir(input_directory)

result_fname = str(dir_to_save + '/Result.txt')
r_h = open(result_fname, 'w')

for category in categories:
    i = 0
    avg_pesq = 0
    avg_stoi = 0
    category_path = os.path.join(input_directory, category)
    files = os.listdir(category_path)
    for file in files:
        i += 1
        file_path = os.path.join(category_path, file)
        audio_data, _ = librosa.load(file_path, sr=target_sample_rate)  # 不写sr=None会有一个默认采样率
        targets_path = find_pair(str(file_path))
        targets, _ = librosa.load(targets_path, sr=target_sample_rate)
        # 输入model
        num_segments = math.ceil(len(audio_data) / (target_sample_rate * target_length_seconds))
        outputs_wav, targets_wav = enhance_one_track(num_segments, audio_data, targets)
        # 更换格式
        outputs_wav = outputs_wav.cpu().detach().numpy()
        targets_wav = targets_wav.cpu().detach().numpy()
        len_tar = targets.shape[0]
        # print(len_tar)
        outputs_wav = outputs_wav[:, :len_tar]
        targets_wav = targets_wav[:, :len_tar]
        # 如果要保存音频使用outputs_wav[0]
        # 计算指标
        pesq = cal_pesq(outputs_wav, targets_wav)
        stoi = cal_stoi(outputs_wav, targets_wav)
        avg_pesq = avg_pesq + pesq[0]
        avg_stoi = avg_stoi + stoi[0]
        # print("pesq is:", pesq, "stoi is:", stoi)
    ave_pesq = avg_pesq / i
    ave_stoi = avg_stoi / i
    r_h.write(category + "'utils average pesq is: " + str(ave_pesq) + "\n")
    r_h.write(category + "'utils average stoi is: " + str(ave_stoi) + "\n")
    print(category, "'utils average pesq is:", ave_pesq)
    print(category, "'utils average stoi is:", ave_stoi)
r_h.close()
