"""
Reference:

- Zhang, Hang, Chongruo Wu, Zhongyue Zhang, Yi Zhu, Zhi Zhang, Haibin Lin, Yue Sun et al. "Resnest: Split-attention networks." arXiv preprint arXiv:2004.08955 (2020)
"""

import torch
from dcsaunet import resnet

ResNet = resnet.ResNet
Bottleneck = resnet.Bottleneck


def CSA(pretrained=False, root='~/.encoding/models', **kwargs):
    model = ResNet(Bottleneck, [1, 1, 1, 1],
                   radix=2, groups=1, bottleneck_width=64,
                   deep_stem=True, stem_width=32, avg_down=True,
                   avd=True, avd_first=False, **kwargs)
# stem_width影响编码上面的,还影响csa块是否需要改变通道数 (self.inplanes=stem_width*2)
    # if stride != 1 or self.inplanes != planes * block.expansion or inchannel != 0:
    return model
