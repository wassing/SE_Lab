import os

import librosa
import numpy as np
import matplotlib.pyplot as plt
import torch


def plot_spectrogram(spectrogram, save_location, save_name):
    """
    绘制并保存语谱图。

    参数:
    spectrogram (numpy.ndarray): 表示语谱图的二维数组。
    save_location (int): 整型变量，用于控制保存目录。
    save_name (str): 字符串变量，用于文件名。
    """
    if not isinstance(spectrogram, np.ndarray):
        spectrogram = spectrogram.cpu().numpy()
    if spectrogram.ndim != 2:
        spectrogram = np.sqrt(spectrogram[..., 0] ** 2 + spectrogram[..., 1] ** 2)

    spectrogram = librosa.amplitude_to_db(spectrogram, ref=np.max)

    # 绘制语谱图
    N = spectrogram.shape[1]
    plt.figure(figsize=(10, 4))
    plt.imshow(spectrogram, aspect='auto', origin='lower', cmap='jet')
    cbar = plt.colorbar(format='%+2.0f dB')
    cbar.ax.tick_params(labelsize=16)
    if save_name == "Res":
        plt.clim(-80, 5)
    else:
        plt.clim(-80, 5)
    plt.yticks((0, 160), (0, 16))
    plt.xticks((0, N), (0, N/100))
    plt.xlabel('Times(s)', fontsize=18)
    plt.ylabel('Fre(kHz)', fontsize=18)
    plt.tight_layout()

    # 定义保存路径
    save_path = os.path.join('images_损失因果', f'image{save_location}', f'{save_name}.tiff')
    save_path1 = os.path.join('images_损失因果', f'image{save_location}', f'{save_name}.jpg')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)  # 创建目录，如果不存在的话
    plt.savefig(save_path)
    plt.savefig(save_path1)
    plt.close()
