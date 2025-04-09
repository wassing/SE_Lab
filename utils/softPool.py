import torch
import torch.nn.functional as F
import torch.nn as nn


class SoftPool2d(nn.Module):
    def __init__(self, kernel_size, stride=None):
        super().__init__()
        # 统一 kernel_size 和 stride 为元组
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        if stride is None:
            self.stride = self.kernel_size
        else:
            self.stride = (stride, stride) if isinstance(stride, int) else stride

    def forward(self, x):
        # Get input sizes
        _, c, h, w = x.size()
        e_x = torch.sum(torch.exp(x), dim=1, keepdim=True)
        y = F.avg_pool2d(x.mul(e_x), self.kernel_size, stride=self.stride).mul_(sum(self.kernel_size)).div_(
            F.avg_pool2d(e_x, self.kernel_size, stride=self.stride).mul_(sum(self.kernel_size)))
        return y

