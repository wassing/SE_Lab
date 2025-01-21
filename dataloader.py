import os
import random

import librosa
import soundfile as sf
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import config as cfg


# # If you don't set the data type to object when saving the data...
# np_load_old = np.load
# np.load = lambda *a, **k: np_load_old(*a, allow_pickle=True, **k)


def create_dataloader(mode):
    desried_length = cfg.desired_length
    if mode == 'train':
        return DataLoader(
            dataset=WaveDataset(mode, desried_length),
            batch_size=cfg.batch[0],
            shuffle=True,
            num_workers=0,
            pin_memory=True,
            drop_last=True,
            sampler=None
        )
    elif mode == 'valid':
        return DataLoader(
            dataset=WaveDataset(mode, desried_length),
            batch_size=cfg.batch[1], shuffle=False, num_workers=0
        )
    elif mode == 'test':
        return DataLoader(
            dataset=WaveDataset(mode, desried_length),
            batch_size=cfg.batch[2], shuffle=False, num_workers=0
        )


class WaveDataset(Dataset):
    def __init__(self, mode, desired_lenth):
        if mode == 'train':
            self.desired_length = desired_lenth
            self.mode = 'train'
            print('<Training dataset>')
            print('Load the data...')
            self.noisy_dirs = scan_directory(cfg.train_dataset_dir)
            self.clean_dirs = find_pair1(self.noisy_dirs)
        elif mode == 'valid':
            self.mode = 'valid'
            print('<Validation dataset>')
            print('Load the data...')
            self.noisy_dirs = scan_directory(cfg.vali_dataset_dir)
            self.clean_dirs = find_pair1(self.noisy_dirs)
        elif mode == 'test':
            # load data
            self.mode = 'test'
            print('<Test dataset>')
            print('Load the data...')
            self.noisy_dirs = scan_directory(cfg.test_noisy_dir)
            self.clean_dirs = find_pair1(self.noisy_dirs)

    def __len__(self):
        return len(self.noisy_dirs)  # 返回数据集的长度，即带噪语音的数量

    def __getitem__(self, idx):
        if self.mode == 'valid' or self.mode == 'test':
            # print(self.noisy_dirs[idx])
            inputs = addr2wav(self.noisy_dirs[idx])
            targets = addr2wav(self.clean_dirs[idx])
            assert inputs.shape[0] == targets.shape[0]
            return inputs, targets

        # read the wav
        inputs = addr2wav(self.noisy_dirs[idx])
        targets = addr2wav(self.clean_dirs[idx])
        # 归一化
        c = np.sqrt(len(inputs) / np.sum(inputs ** 2.0))
        inputs, targets = inputs * c, targets * c
        if self.mode == 'train':
            # 切割或填补到3s
            if inputs.shape[0] >= self.desired_length:
                max_start = inputs.shape[0] - self.desired_length
                start = random.randint(0, max_start)
                inputs = inputs[start:start + self.desired_length]
                targets = targets[start:start + self.desired_length]
            else:
                padding_length = self.desired_length - inputs.shape[0]
                inputs = np.pad(inputs, (0, padding_length), 'constant')
                targets = np.pad(targets, (0, padding_length), 'constant')
        # transform to torch from numpy
        assert inputs.shape[0] == targets.shape[0]
        return inputs, targets


######################################################################################
#                                  tools                                             #
######################################################################################
def scan_directory(dir_name):
    if os.path.isdir(dir_name) is False:
        print("[Error] There is no directory '%s'." % dir_name)
        exit()

    addrs = []
    for subdir, dirs, files in os.walk(dir_name):
        for file in files:
            if file.endswith(".wav"):
                filepath = os.path.join(subdir, file)
                addrs.append(filepath)
    return addrs


def find_pair1(noisy_dirs):
    clean_dirs = []
    for i in range(len(noisy_dirs)):
        addrs = noisy_dirs[i]
        if addrs.endswith(".wav"):
            addr_clean = str(addrs).replace('noisy', 'clean')
            clean_dirs.append(addr_clean)

    return clean_dirs


def find_pair(noisy_dirs):
    clean_dirs = []
    for i in range(len(noisy_dirs)):
        addrs = noisy_dirs[i]
        if addrs.endswith(".wav"):
            addr_clean = str(addrs).replace('noisy', 'clean')
            directory, filename = os.path.split(addr_clean)
            directory = os.path.dirname(directory)
            name_parts = filename.split('_')
            # 重新构建新文件名
            new_filename = f"{name_parts[0]}_{name_parts[1]}_{name_parts[2]}.WAV"
            # 构建新的文件路径
            addr_clean = os.path.join(directory, new_filename)
            clean_dirs.append(addr_clean)
    return clean_dirs


def addr2wav(addr):
    wav, fs = sf.read(addr)
    wav = librosa.resample(wav, orig_sr=fs, target_sr=cfg.fs)
    return wav
