import librosa
import math
import numpy as np
import torch
import time
import os
from models import TaylorSENet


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
            n_fft=512,
            hop_length=100,
            win_length=400,
            window=torch.hann_window(400).to(DEVICE))
        # print(outputs_wavseg.shape)
        wavlist.append(outputs_wavseg)
    total_wav = torch.cat(wavlist, dim=1)
    # print(total_wav.shape)
    return total_wav


def enhance_one_track(num, audio):
    total_out_list = []
    total_tar_list = []
    for i in range(num + 1):
        start_sample = int(i * 48000)
        end_sample = int((i + 1) * 48000)
        segment = audio[start_sample:min(end_sample, len(audio))]  # 分段
        if len(segment) < int(48000):
            padding_length = 48000 - len(segment)
            segment = np.pad(segment, (0, padding_length), 'constant')
        # 放到GPU
        segment = torch.tensor(segment)
        segment = segment.unsqueeze(0)
        segment = segment.float().to(DEVICE)
        model.eval()
        with torch.no_grad():
            output_seg = model(segment)
        total_out_list.append(output_seg)
    total_out = concatenate(total_out_list)

    return total_out  #


DEVICE = 'cuda'
model = TaylorSENet().to(DEVICE)
job_dir = './models/'
logs_dir = './logs/'
chkpt_model = 'EXPERIMENT_NUMBER_1.5_TaylorSENet_SDR'
chkpt = str("opt")
chkpt_path = job_dir + chkpt_model + '/chkpt_' + chkpt + '.pt'
checkpoint = torch.load(chkpt_path)
model.load_state_dict(checkpoint['model'])

folder_path = 'dataset/test/noisy/babble'
# audio_data, _ = librosa.load("dataset/test/clean/DR1_FDAC1_SI844.WAV", sr=16000)

for root, dirs, files in os.walk(folder_path):
    for file in files:
        file_path = os.path.join(root, file)
        start_time = time.time()
        audio_data, _ = librosa.load(file_path, sr=16000)
        num_segments = math.ceil(len(audio_data) / 48000)
        outputs_wav = enhance_one_track(num_segments, audio_data)
        inference_time = time.time() - start_time
        real_time = num_segments
        rtf = inference_time / real_time
        print("Real-Time Factor (RTF):", rtf)
