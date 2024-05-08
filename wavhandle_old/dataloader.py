import os
import soundfile
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import config as cfg
import torch.nn.functional as F



# # If you don't set the data type to object when saving the data...
# np_load_old = np.load
# np.load = lambda *a, **k: np_load_old(*a, allow_pickle=True, **k)


def create_dataloader(mode, type=0, snr=0):
    if mode == 'train':
        return DataLoader(
            dataset=Wave_Dataset(mode),
            batch_size=cfg.batch,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
            drop_last=True,
            sampler=None
        )
    elif mode == 'valid':
        return DataLoader(
            dataset=Wave_Dataset(mode),
            batch_size=cfg.batch, shuffle=False, num_workers=0
        )
    elif mode == 'test':
        return DataLoader(
            dataset=DatasetTest(mode, type, snr),
            batch_size=cfg.batch, shuffle=False, num_workers=0
        )


class Wave_Dataset(Dataset):
    def __init__(self, mode):
        # load data
        if mode == 'train':
            self.mode = 'train'
            print('<Training dataset>')
            print('Load the data...')
            self.input_path = cfg.train_dataset_dir
            self.input = np.load(self.input_path)
        elif mode == 'valid':
            self.mode = 'valid'
            print('<Validation dataset>')
            print('Load the data...')
            self.input_path = cfg.vali_dataset_dir  # 地址
            self.input = np.load(self.input_path)
            # # if you want to use a part of the dataset
            # self.input = self.input[:500]
        # elif mode == 'test':    # 没用到
        #     self.mode = 'test'
        #     print('<Test dataset>')
        #     print('Load the data...')
        #     self.noisy_dirs = scan_directory(cfg.test_noisy_dir)
        #     self.clean_dirs = find_pair(self.noisy_dirs)
        #     # see和unseen暂时不写
        #     # self.input = np.load(self.input_path)
        #     # self.input = self.input[type][snr]

    def __len__(self):
        return len(self.input)

    def __getitem__(self, idx):
        inputs = self.input[idx][0]
        targets = self.input[idx][1]

        # transform to torch from numpy
        inputs = torch.from_numpy(inputs)
        targets = torch.from_numpy(targets)

        return inputs, targets


class DatasetTest(Dataset):
    def __init__(self, mode, type, snr):
        if mode == 'test':
            # load data
            self.mode = 'test'
            print('<Test dataset>')
            print('Load the data...')
            self.noisy_dirs = scan_directory(cfg.test_noisy_dir)
            self.clean_dirs = find_pair(self.noisy_dirs)

    def __len__(self):
        return len(self.noisy_dirs)  # 返回数据集的长度，即带噪语音的数量

    def __getitem__(self, idx):
        desired_length = 3 * cfg.fs
        # read the wav
        inputs = addr2wav(self.noisy_dirs[idx])
        targets = addr2wav(self.clean_dirs[idx])

        # transform to torch from numpy
        inputs = torch.from_numpy(inputs)
        targets = torch.from_numpy(targets)

        return inputs, targets


######################################################################################
#                   tools                                                            #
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


# def find_pair(noisy_dirs):
#     clean_dirs = []
#     for i in range(len(noisy_dirs)):
#         addrs = noisy_dirs[i]
#         if addrs.endswith(".wav"):
#             addr_noisy = str(addrs)
#             addr_clean = str(addrs).replace('noisy', 'clean')
#             clean_dirs.append(addr_clean)
#     return clean_dirs
def find_pair(noisy_dirs):
    clean_dirs = []
    for i in range(len(noisy_dirs)):
        addrs = noisy_dirs[i]
        if addrs.endswith(".wav"):
            addr_noisy = str(addrs)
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
    wav, fs = soundfile.read(addr)
    return wav
