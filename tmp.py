# import torch
# from models import TaylorSENet
# import torch.nn as nn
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
#
import math
import matplotlib.pyplot as plt

warm_up_epochs = 5
total_epochs = 160
eta_min = 0

def warm_up_with_cosine_lr(epoch, warm_up_epochs, total_epochs, eta_min=0):
    if epoch < warm_up_epochs:
        return epoch / warm_up_epochs
    else:
        return max(eta_min, 0.5 * (1 + math.cos((epoch - warm_up_epochs) / (total_epochs - warm_up_epochs) * math.pi)))

initial_lr = 2e-4

# 计算每个 epoch 对应的学习率
lr_values = [initial_lr * warm_up_with_cosine_lr(epoch, warm_up_epochs, total_epochs) for epoch in range(total_epochs)]
a = initial_lr * warm_up_with_cosine_lr(1, warm_up_epochs, total_epochs)
print(a)
# 绘制学习率曲线
plt.plot(range(total_epochs), lr_values)
plt.xlabel('Epoch')
plt.ylabel('Learning Rate')
plt.title('Learning Rate Schedule')
plt.grid(True)
plt.show()
