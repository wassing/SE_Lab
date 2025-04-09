import librosa
import torch
from tools_for_estimate import cal_pesq, cal_stoi, pesq_mos
import soundfile as sf
import config as cfg
import numpy as np
from models import TaylorSENet
import math
from dataloader import find_pair1, create_dataloader
from tools_for_model import Bar
import torch.nn.functional as F
from utils.compute_metrics import compute_metrics
from utils.plot_pic import plot_spectrogram
from thop import profile


###############################################################################
#                                    Test                                     #
###############################################################################
def enhance_total(audio, batch_num):
    audio = audio.float().to(DEVICE)
    c = torch.sqrt(len(audio[0]) / torch.sum(audio[0] ** 2.0))
    audio = audio * c
    model.eval()
    with torch.no_grad():
        output = model(audio,None, None, None) # inputs=audio, batch_num=batch_num, targets=None, c=None

    output = output.permute(0, 3, 2, 1)
    batch_spec_mag, batch_spec_phase = torch.norm(output, dim=-1) ** 2.0, \
        torch.atan2(output[..., -1], output[..., 0])
    output = torch.stack((batch_spec_mag * torch.cos(batch_spec_phase),
                       batch_spec_mag * torch.sin(batch_spec_phase)), dim=-1)
    output = torch.istft(
        output,
        n_fft=cfg.fft_len,
        hop_length=cfg.win_inc,
        win_length=cfg.win_len,
        length=len(audio[0]),
        return_complex=False,
        window=torch.hann_window(cfg.win_len).to(DEVICE))
    output = output / c
    return output


# Set device
DEVICE = torch.device("cuda")
# Set model
model = TaylorSENet().to(DEVICE)
target_length_seconds = 1
###############################################################################
#                        Set a log file to store progress.                    #
#               Set a hps file to store hyper-parameters information.         #
###############################################################################
# Set a log file to store progress.
job_dir = 'models/'
logs_dir = 'logs/'
chkpt_model = '谐波损失非因果'
dir_to_save = job_dir + chkpt_model
wav_save = 'dataset/DS_10283_2791/enhancedWav/'
# chkpt = str("52")
# chkpt_path = job_dir + chkpt_model + '/chkpt_' + chkpt + '.pt'
# checkpoint = torch.load(chkpt_path)
# model.load_state_dict(checkpoint['model'])

# macs, params = profile(model, inputs=torch.randn())
# print("MACs is:", macs, "\nParams is:", params)

# Set a hps file to store hyper-parameters information.
hps_fname = str(dir_to_save + '/hp_str.txt')
# fp_h = open(hps_fname, 'w')
#
# with open('config.py', 'r') as f:
#     hp_str = ''.join(f.readlines())
# fp_h.write(hp_str)
# fp_h.close()
print('Starting test run')
input_directory = cfg.test_noisy_dir
result_fname = str(dir_to_save + '/Result.txt')
# r_h = open(result_fname, 'w')
test_loader = create_dataloader('test')

for chkpt_num in range(30, 91):
    chkpt = str(chkpt_num)
    print(f"\n{'=' * 40}\nProcessing checkpoint: {chkpt}\n{'=' * 40}")

    # 初始化模型
    model = TaylorSENet().to(DEVICE)

    try:
        # 加载检查点
        chkpt_path = f"{dir_to_save}/chkpt_{chkpt}.pt"
        checkpoint = torch.load(chkpt_path, map_location=DEVICE)
        model.load_state_dict(checkpoint['model'])
        print(f"成功加载检查点 {chkpt}")
    except Exception as e:
        print(f"无法加载检查点 {chkpt}: {str(e)}")
        continue
    avg_pesq = 0
    avg_stoi = 0
    batch_num = 0
    metrics_total = np.zeros(6)
    for audio_data, targets in Bar(test_loader):
        targets_plot = targets
        batch_num += 1
        # 输入model
        outputs_wav = enhance_total(audio_data, batch_num)
        # 更换格式
        outputs_wav = outputs_wav.cpu().detach().numpy()
        targets = targets.cpu().detach().numpy()
        len_tar = targets.shape[1]
        outputs_wav = outputs_wav[:, :len_tar]
        # 计算指标
        pesq = pesq_mos(outputs_wav, targets)   # 因为batch=1所以不用考虑每个批次batch平均值问题
        stoi = cal_stoi(outputs_wav, targets)
        metrics = compute_metrics(targets[0], outputs_wav[0], cfg.fs, 0)
        metrics = np.array(metrics)
        metrics_total += metrics
        # 如果要保存音频使用outputs_wav[0]
        if pesq == [1e-5]:
            sf.write(f"{wav_save}abnormal{batch_num}.wav", outputs_wav[0], cfg.fs)
            sf.write(f"{wav_save}abnormal_clean{batch_num}.wav", targets[0], cfg.fs)
        avg_pesq = avg_pesq + pesq[0]
        avg_stoi = avg_stoi + stoi[0]
        # r_h.write("pesq is: " + str(pesq) + "stoi is: " + str(stoi) + "\n")
        # print("pesq is:", pesq, "stoi is:", stoi)
        # if batch_num == 317:
        #     audio_data = audio_data.cpu().detach().numpy()
        #     metric317_noisy = compute_metrics(targets[0], audio_data[0], cfg.fs, 0)
        #     print(metrics, metric317_noisy)
        #     plot_spectrogram((torch.norm(torch.stft(
        #         targets_plot,
        #         n_fft=cfg.fft_len,
        #         hop_length=cfg.win_inc,
        #         win_length=cfg.win_len,
        #         return_complex=False,
        #         window=torch.hann_window(cfg.win_len).to(audio_data.device)), dim=-1)**0.5).squeeze(0), batch_num, "clean_mag")

    ave_pesq = avg_pesq / batch_num
    ave_stoi = avg_stoi / batch_num
    metrics_avg = metrics_total / batch_num
    # r_h.write("average pesq is: " + str(ave_pesq) + "\n")
    # r_h.write("average stoi is: " + str(ave_stoi) + "\n")
    # r_h.write("pesq: {:.4f}, csig: {:.4f}, cbak: {:.4f}, covl: {:.4f}, ssnr: {:.4f}, stoi: {:.4f}\n".format(
    #         metrics_avg[0], metrics_avg[1], metrics_avg[2], metrics_avg[3], metrics_avg[4], metrics_avg[5]))
    print('pesq: ', metrics_avg[0], 'csig: ', metrics_avg[1], 'cbak: ', metrics_avg[2],
          'covl: ', metrics_avg[3], 'ssnr: ', metrics_avg[4], 'stoi: ', metrics_avg[5])
    print("utils average pesq is:", ave_pesq)
    print("utils average stoi is:", ave_stoi)
    # r_h.close()

