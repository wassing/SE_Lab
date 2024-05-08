"""ResNet variants"""
import math
import torch.nn as nn
from tools_for_model import NormSwitch
from utils.ema_attention import EMA
from utils.seaAttention import Sea_Attention
from dcsaunet import splat

__all__ = ['ResNet', 'Bottleneck']



class Bottleneck(nn.Module):
    """ResNet Bottleneck
    """
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None,   # inplanes=64， planes=16
                 radix=1, cardinality=1, bottleneck_width=64,
                 avd=False, avd_first=False, dilation=1, is_first=False,
                 rectified_conv=False, rectify_avg=False,
                 norm_layer=None, dropblock_prob=0.0, last_gamma=False, number=1, custom=0):
        super(Bottleneck, self).__init__()
        group_width = int(planes * (bottleneck_width / 64.)) * cardinality  # =plans=16

        # self.seaAttention = Sea_Attention(inplanes, 16, 4, activation=nn.PReLU)
        self.conv1 = nn.Conv2d(inplanes, group_width, kernel_size=1, bias=False)
        self.bn1 = norm_layer("cLN", "2D", group_width)
        self.relu1 = nn.PReLU(group_width)
        self.dropblock_prob = dropblock_prob
        self.radix = radix

        if radix >= 1:
            self.conv2 = splat.SplAtConv2d(
                group_width, group_width, kernel_size=3,
                stride=stride, padding=dilation,
                dilation=dilation, groups=cardinality, bias=False,
                radix=radix, rectify=rectified_conv,
                rectify_avg=rectify_avg,
                norm_layer=norm_layer,
                dropblock_prob=dropblock_prob)
        else:
            self.conv2 = nn.Conv2d(
                group_width, group_width, kernel_size=3, stride=stride,
                padding=dilation, dilation=dilation,
                groups=cardinality, bias=False)
            self.bn2 = norm_layer(group_width)

        self.conv3 = nn.Conv2d(
            group_width, planes * 4, kernel_size=1, bias=False)
        self.bn3 = norm_layer("cLN", "2D", planes * 4)
        self.relu3 = nn.PReLU(planes * 4)
        self.downsample = downsample
        self.dilation = dilation
        self.stride = stride
        self.ema = EMA(planes * 4)
        # self.dp = nn.Dropout(0.1)

    def forward(self, x):
        residual = x

        # x = self.seaAttention(x)
        # x = self.ema(x)
        out = self.conv1(x)
        # out = self.dp(out)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        # out = self.dp(out)
        if self.radix == 0:
            out = self.bn2(out)
            out = self.relu1(out)

        out = self.conv3(out)
        # out = self.dp(out)
        out = self.bn3(out)
        out = self.ema(out)

        if self.downsample is not None:     # 控制通道数变化的，开始是128后面通道变化都是由此控制
            residual = self.downsample(x)
        out += residual
        out = self.relu3(out)

        return out


class ResNet(nn.Module):
    def __init__(self, block, layers, radix=1, groups=1, bottleneck_width=64,
                 num_classes=1000, dilated=False, dilation=2,
                 deep_stem=False, stem_width=16, avg_down=False,
                 rectified_conv=False, rectify_avg=False,
                 avd=False, avd_first=False,
                 final_drop=0.0, dropblock_prob=0,
                 last_gamma=False, norm_layer=NormSwitch):
        self.cardinality = groups
        self.bottleneck_width = bottleneck_width
        self.inplanes = stem_width * 2
        self.avg_down = avg_down
        # ResNeSt params
        self.radix = radix
        self.avd = avd
        self.avd_first = avd_first
        self.last_gamma = last_gamma

        super(ResNet, self).__init__()
        self.rectified_conv = rectified_conv
        self.rectify_avg = rectify_avg
        # ConvFea[0]是编码底下的,解码上面的;inchannel是解码下面的
        ConvFea = [16, 16, 16, 16]  # [32,64,128,256,512]
        self.layer1 = self._make_layer(block, ConvFea[0], layers[0], norm_layer=norm_layer, is_first=False)

        self.layer2 = self._make_layer(block, ConvFea[1], layers[1], stride=1, norm_layer=norm_layer)

        self.layer3 = self._make_layer(block, ConvFea[2], layers[2], stride=1,
                                       dilation=1, norm_layer=norm_layer,
                                       dropblock_prob=dropblock_prob)

        self.layer4 = self._make_layer(block, ConvFea[2], layers[3], stride=1,
                                       dilation=1, norm_layer=norm_layer,
                                       dropblock_prob=dropblock_prob)

        self.layer5 = self._make_layer(block, ConvFea[1], layers[0], stride=1,
                                       dilation=1, norm_layer=norm_layer,
                                       dropblock_prob=dropblock_prob, inchannel=128)  # 1024
        self.layer6 = self._make_layer(block, ConvFea[0], layers[1], stride=1,
                                       dilation=1, norm_layer=norm_layer,
                                       dropblock_prob=dropblock_prob, inchannel=128)  # 512
        self.layer7 = self._make_layer(block, ConvFea[0], layers[2], stride=1, norm_layer=norm_layer,
                                       inchannel=128)
        self.layer8 = self._make_layer(block, ConvFea[0], layers[3], norm_layer=norm_layer, is_first=False,
                                       inchannel=128)
        # ConvFea[0]是编码底下的,解码上面的;inchannel是解码下面的

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            # elif isinstance(m, norm_layer):   # 改因为NormSwitch以及提供了该功能
            #     m.weight.data.fill_(1)
            #     m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1, dilation=1, norm_layer=None,
                    dropblock_prob=0.0, is_first=True, inchannel=0):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion or inchannel != 0:
            if inchannel != 0:
                self.inplanes = inchannel
            down_layers = []
            if self.avg_down:
                down_layers.append(nn.Conv2d(self.inplanes, planes * block.expansion,
                                             kernel_size=1, stride=stride, bias=False))
            down_layers.append(norm_layer("cLN", "2D", planes * block.expansion))
            down_layers.append(nn.PReLU(planes * block.expansion))
            downsample = nn.Sequential(*down_layers)

        layers = []
        if dilation == 1 or dilation == 2:
            layers.append(block(self.inplanes, planes, stride, downsample=downsample,   # inplanes=64， planes=16
                                radix=self.radix, cardinality=self.cardinality,
                                bottleneck_width=self.bottleneck_width,
                                avd=self.avd, avd_first=self.avd_first,
                                dilation=1, is_first=is_first, rectified_conv=self.rectified_conv,
                                rectify_avg=self.rectify_avg,
                                norm_layer=norm_layer, dropblock_prob=dropblock_prob,
                                last_gamma=self.last_gamma, custom=inchannel))
        else:
            raise RuntimeError("=> unknown dilation size: {}".format(dilation))

        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes,
                                radix=self.radix, cardinality=self.cardinality,
                                bottleneck_width=self.bottleneck_width,
                                avd=self.avd, avd_first=self.avd_first,
                                dilation=dilation, rectified_conv=self.rectified_conv,
                                rectify_avg=self.rectify_avg,
                                norm_layer=norm_layer, dropblock_prob=dropblock_prob,
                                last_gamma=self.last_gamma))

        return nn.Sequential(*layers)
