# import torch
# from thop import profile
# from models import TaylorSENet
# import torch.nn as nn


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
# input_data = torch.randn(1, 48000)
# model = TaylorSENet()
# with torch.no_grad():
#     model.eval()
#     intermediate_output = model(input_data)
#     # print(model)
# total_params = calculate_total_params(model)
# print('total params   : %d (%.2f M, %.2f MBytes)\n' %
#       (total_params,
#        total_params / 1000000.0,
#        total_params * 4.0 / 1000000.0))

# 计算MACs
# import torch
# from thop import profile
# from models import TaylorSENet
# import torch.nn as nn
# from utils.softPool import SoftPool2d
#
#
# def count_softpool_macs(module, input, output):
#     x = input[0]
#     b, c, h_in, w_in = x.shape
#     kh, kw = module.kernel_size
#     sh, sw = module.stride
#     h_out = (h_in - kh) // sh + 1
#     w_out = (w_in - kw) // sw + 1
#
#     # 计算 e_x 的指数和求和
#     macs_exp = c * h_in * w_in  # 指数运算
#     macs_sum = c * h_in * w_in  # 通道求和（近似）
#
#     # x.mul(e_x) 的逐元素乘法
#     macs_mul = c * h_in * w_in
#
#     # 分子路径：avg_pool + 标量乘法
#     macs_avg1 = c * h_out * w_out * (kh * kw + 1)  # 平均池化
#     macs_mul1 = c * h_out * w_out  # 乘以 sum(kernel_size)
#
#     # 分母路径：avg_pool + 标量乘法
#     macs_avg2 = 1 * h_out * w_out * (kh * kw + 1)  # 平均池化
#     macs_mul2 = 1 * h_out * w_out  # 乘以 sum(kernel_size)
#
#     # 最终除法
#     macs_div = c * h_out * w_out
#
#     total_macs = macs_exp + macs_sum + macs_mul + macs_avg1 + macs_mul1 + macs_avg2 + macs_mul2 + macs_div
#
#     module.total_ops += total_macs
#
#
# model = TaylorSENet()
# input_data = torch.randn(1, 16000)
# macs, params = profile(model, inputs=(input_data,), custom_ops={SoftPool2d: count_softpool_macs})
# print(macs, params)
#
# import torch
# import numpy as np
#
# corr_factor = torch.tensor(np.load("./harmonic_integrate_matrix.npy"), dtype=torch.float).unsqueeze(0)
# loc = torch.tensor(np.load("./harmonic_loc.npy"), dtype=torch.float).unsqueeze(0)
# print(corr_factor.shape)


import os
import shutil
from pathlib import Path


def classify_wav_files(txt_path, src_dir, output_root, copy=True):
    """
    根据分类信息整理.wav音频文件

    :param txt_path: 包含分类信息的txt文件路径
    :param src_dir: 原始音频文件所在目录
    :param output_root: 分类后文件的根目录
    :param copy: 是否复制文件（默认为移动文件）
    """
    # 创建输出根目录
    Path(output_root).mkdir(parents=True, exist_ok=True)

    with open(txt_path, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                # 解析行内容
                parts = line.split()
                if len(parts) != 3:
                    raise ValueError(f"行格式错误，应有3列，实际得到{len(parts)}列")

                file_base, scene, snr = parts

                # 构造完整文件名（添加.wav扩展名）
                filename = f"{file_base}.wav"
                src_file = Path(src_dir) / filename

                # 检查源文件是否存在
                if not src_file.exists():
                    raise FileNotFoundError(f"未找到音频文件: {filename}")

                # 转换信噪比并创建目标路径
                snr_float = float(snr)
                target_dir = Path(output_root) / scene / f"{snr_float:.1f}"
                target_dir.mkdir(parents=True, exist_ok=True)

                # 执行文件操作
                dest_path = target_dir / filename
                if copy:
                    shutil.copy2(src_file, dest_path)
                    action = "复制"
                else:
                    shutil.move(str(src_file), str(dest_path))
                    action = "移动"

                print(f"已{action} {filename} 到 {target_dir}")

            except Exception as e:
                print(f"处理第{line_num}行时出错: {line}")
                print(f"错误信息: {str(e)}")
                print("跳过此条目...")
                continue


if __name__ == "__main__":
    # 使用示例
    classify_wav_files(
        txt_path="dataset/DS_10283_2791/log_testset.txt",  # 分类信息文件路径
        src_dir="dataset/DS_10283_2791/clean_testset_wav",  # 原始音频文件目录
        output_root="dataset/DS_10283_2791/chap5_clean",  # 分类后文件根目录
        copy=True  # 测试时建议先复制文件
    )