import torch
from torch import nn

from utils.softPool import soft_pool2d


class EMA(nn.Module):
    def __init__(self, channels, c2=None, factor=32):
        super(EMA, self).__init__()
        self.groups = factor
        assert channels // self.groups > 0
        self.softmax = nn.Softmax(1)   # 在频率维度上做softmax,所有频率点之和为1
        self.agp = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(channels // self.groups, channels // self.groups)
        self.conv1x1 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=3, stride=1, padding=(0,1))
        self.pad = nn.ConstantPad2d((0, 0, 4, 0), value=0.)
        self.pad2 = nn.ConstantPad2d((0, 0, 2, 0), value=0.)
        self.pool = nn.AvgPool2d((5, 1), 1)

    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.reshape(b * self.groups, -1, h, w)  # b*g,c//g,h,w
        x_h = soft_pool2d(group_x, (1, w), (1, 1))
        # padding = torch.zeros((x_h.size(0), x_h.size(1), 1, 1), dtype=x_h.dtype, device=x_h.device)
        # padded_tensor = torch.cat([padding, x_h], dim=2)
        # shifted_tensor = padded_tensor[:, :, :-1, :]
        # x_h = torch.cat([x_h, shifted_tensor], dim=-1)

        group_pad = self.pad(group_x)
        x_w = soft_pool2d(group_pad, (5, 1), (1, 1))

        # x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=3))
        x_h, x_w = torch.split(hw, [1, w], dim=3)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.sigmoid())
        group_pad = self.pad2(group_x)
        x2 = self.conv3x3(group_pad)
        x11 = self.softmax(self.agp(x1))
        # x12 = x2.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, hw
        x21 = self.softmax(self.agp(x2))
        # x22 = x1.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, hw
        weights = (x11 * x2 + x21 * x1)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)