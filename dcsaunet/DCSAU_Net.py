import torch.nn as nn
import torch.nn.functional as F
import torch
from dcsaunet.encoder import CSA
from tools_for_model import TCMList, HighOrderBlock, SqueezedTCM
from tools_for_model import NormSwitch
from tools_for_model import GateConv2d, GateConvTranspose2d
import config as cfg
from utils.seaAttention import Sea_Attention


csa_block = CSA()


class Up(nn.Module):
    """Upscaling"""

    def __init__(self, c):
        super().__init__()

        # self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        deconv_list = []
        deconv_list.append(GateConvTranspose2d(2*c, 2*c, (1, 3), (1, 2)))
        deconv_list.append(NormSwitch('cLN', "2D", 2*c))
        deconv_list.append(nn.PReLU(2*c))
        self.deconv = nn.Sequential(*deconv_list)

    def forward(self, x1, x2):
        # input is CHW

        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        x = self.deconv(x)
        return x


class Down_conv(nn.Module):
    """Downscaling"""

    def __init__(self, channels, k):
        super(Down_conv, self).__init__()
        self.conv = nn.Sequential(
            GateConv2d(channels, channels, k, stride=(1, 2), padding=(0, 0, 0, 0)),
            NormSwitch('cLN', "2D", channels),
            nn.PReLU(channels)
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class PFC(nn.Module):
    def __init__(self, channels, in_c, kernel_size=(2, 3)):
        super(PFC, self).__init__()
        self.in_c = in_c
        self.input_layer = nn.Sequential(
            nn.ConstantPad2d((0, 0, 1, 0), value=0.),
            nn.Conv2d(self.in_c, channels, kernel_size, padding=0),
            # nn.Conv2d(3, channels, kernel_size=3, padding= 1),
            NormSwitch('cLN', "2D", channels),
            nn.PReLU(channels))
        self.depthwise = nn.Sequential(
            nn.ConstantPad2d((0, 0, 1, 0), value=0.),
            nn.Conv2d(channels, channels, kernel_size, groups=channels, padding=0),
            NormSwitch('cLN', "2D", channels),
            nn.PReLU(channels))
        self.pointwise = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            NormSwitch('cLN', "2D", channels),
            nn.PReLU(channels))

    def forward(self, x):
        x = self.input_layer(x)
        residual = x
        x = self.depthwise(x)
        x += residual
        x = self.pointwise(x)
        return x


# inherit nn.module
class Model(nn.Module):
    def __init__(self, img_channels, is_encoder_share):
        super(Model, self).__init__()
        self.img_channels = img_channels
        self.pfc = PFC(64, self.img_channels)
        # self.out_conv = nn.Conv2d(128, n_classes, kernel_size=1, stride=1, padding=0)     # 改👇
        self.out_conv = nn.Sequential(
            GateConvTranspose2d(128, 64, (1, 5), (1, 2)),
            NormSwitch("cLN", "2D", 64),
            nn.PReLU(64),
            nn.Conv2d(64, 1, (1, 1), (1, 1)),
            nn.Sigmoid())

        self.down_conv0 = Down_conv(64, (1, 5))
        self.down_conv1 = Down_conv(64, (1, 3))

        self.last_conv_en = nn.Sequential(
            GateConv2d(64, 64, (1,3), (1,2), padding=(0, 0, 0, 0)),
            NormSwitch("cLN", "2D", 64),
            nn.PReLU(64)
        )
        # self.down_conv3 = Down_conv(64)
        # self.down_conv4 = Down_conv(64)
        self.up_conv1 = Up(64)
        # self.up_conv2 = Up(64)
        # self.up_conv3 = Up(64)
        # self.up_conv4 = Up(64)
        # self.up_conv5 = Up(64)  #
        self.down1 = csa_block.layer1
        self.down2 = csa_block.layer2
        self.down3 = csa_block.layer3
        self.down4 = csa_block.layer4
        self.up1 = csa_block.layer5
        self.up2 = csa_block.layer6
        self.up3 = csa_block.layer7
        self.up4 = csa_block.layer8
        self.is_encoder_share = is_encoder_share
        tcm_list = []
        self.dilations = [1, 2, 5, 9]
        for i in range(len(self.dilations)):
            tcm_list.append(SqueezedTCM(5, 64, dilation=self.dilations[i], d_feat=256, is_causal=False,
                                        norm_type='cLN'))
        self.tcm_list = nn.ModuleList(tcm_list)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(dim=1)
        x1 = self.pfc(x)

        x2 = self.down1(x1)
        x3 = self.down_conv0(x2)

        x4 = self.down2(x3)
        x5 = self.down_conv1(x4)

        x6 = self.down3(x5)
        x7 = self.down_conv1(x6)

        x8 = self.down4(x7)
        x9 = self.down_conv1(x8)
        ################################################
        x9_lastconv = self.last_conv_en(x9)
        b_size, c, seq_len, freq_num = x9_lastconv.shape
        x9_t = x9_lastconv.transpose(-2, -1).contiguous()
        # feature_att = self.sea(x9_t)
        # feature_head = feature_att.view(b_size, c, freq_num, seq_len)
        x9_t = x9_t.view(b_size, c * freq_num, seq_len)
        feature_head = x9_t

        if not self.is_encoder_share:
            return feature_head

        for i in range(len(self.dilations)):
            x9_t = self.tcm_list[i](x9_t)
        x9_t = x9_t.view(b_size, c, freq_num, seq_len)
        x9_t = x9_t.transpose(-2, -1).contiguous()
        ################################################

        x10 = self.up_conv1(x9_t, x9_lastconv)   # 更改原代码的跳连接方式原7
        x11 = self.up1(x10)

        x12 = self.up_conv1(x11, x9)    # 更改原代码的跳连接方式原5
        x13 = self.up2(x12)

        x14 = self.up_conv1(x13, x7)     # 更改原代码的跳连接方式原3
        x15 = self.up3(x14)

        x16 = self.up_conv1(x15, x5)     # 更改原代码的跳连接方式原1
        x17 = self.up4(x16)

        x18 = torch.cat([x17, x3], dim=1)
        x19 = self.out_conv(x18)

        return x19.squeeze(dim=1), feature_head
