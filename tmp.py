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

#计算MACs
# import torch
# from thop import profile
# from models import TaylorSENet
# import torch.nn as nn
#
# model = TaylorSENet()
# input_data = torch.randn(1, 16000)
# macs, paramms = profile(model, inputs=(input_data,))
# print(macs, paramms)

import torch
import numpy as np

corr_factor = torch.tensor(np.load("./harmonic_integrate_matrix.npy"), dtype=torch.float).unsqueeze(0)
loc = torch.tensor(np.load("./harmonic_loc.npy"), dtype=torch.float).unsqueeze(0)
print(corr_factor.shape)
