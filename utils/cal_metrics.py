"""
cal1是计算第一阶段的幅度耦合带噪相位
cal2是干净幅度耦合输出的相位（加带噪幅度后）
cal3是干净幅度耦合带噪（input_phase）声相位
"""
import torch
import config as cfg
from utils.compute_metrics import compute_metrics

def cal_metrics(zero_term, out_term, input_phase, targets, c):
    targets_stft = torch.stft(
        targets,
        n_fft=cfg.fft_len,
        hop_length=cfg.win_inc,
        win_length=cfg.win_len,
        return_complex=False,
        window=torch.hann_window(cfg.win_len))

    zero_term = zero_term.permute(0, 3, 2, 1)
    batch_spec_mag, batch_spec_phase = torch.norm(zero_term, dim=-1) ** 2.0, \
        torch.atan2(zero_term[..., -1], zero_term[..., 0])
    out1 = torch.stack((batch_spec_mag * torch.cos(batch_spec_phase),   # 第一阶段的幅度耦合带噪相位
                           batch_spec_mag * torch.sin(batch_spec_phase)), dim=-1)
    out1_istft = torch.istft(
        out1,
        n_fft=cfg.fft_len,
        hop_length=cfg.win_inc,
        win_length=cfg.win_len,
        length=len(targets[0]),
        return_complex=False,
        window=torch.hann_window(cfg.win_len).to('cuda'))
    out1_istft = out1_istft / c

    targets, out1_istft = targets.cpu().detach().numpy(), out1_istft.cpu().detach().numpy()
    metric1 = compute_metrics(targets[0], out1_istft[0], cfg.fs, 0)

# # metric2
    out_term = out_term.permute(0, 3, 2, 1)     # 第一阶段输出
    out2_mag, out2_phase = torch.norm(out_term, dim=-1) ** 2.0, \
        torch.atan2(out_term[..., -1], out_term[..., 0])
#     targets_mag = torch.norm(targets_stft, dim=-1).to('cuda')
#     # 干净幅度耦合out相位
#     cal2 = torch.stack(
#         (targets_mag.permute(0, 2, 1) * torch.cos(out2_phase.permute(0, 2, 1)), targets_mag.permute(0, 2, 1) * torch.sin(out2_phase.permute(0, 2, 1))),
#         dim=1)
#     # res = updata_term / c + torch.stack(
#     #     (targets_mag.permute(0, 2, 1) * torch.cos(input_phase), targets_mag.permute(0, 2, 1) * torch.sin(input_phase)),
#     #     dim=1)
#     cal2_istft = torch.istft(
#         cal2.permute(0, 3, 2, 1),
#         n_fft=cfg.fft_len,
#         hop_length=cfg.win_inc,
#         win_length=cfg.win_len,
#         length=len(targets[0]),
#         return_complex=False,
#         window=torch.hann_window(cfg.win_len).to('cuda'))
#     cal2_istft = cal2_istft.cpu().detach().numpy()
#
#     metric2 = compute_metrics(targets[0], cal2_istft[0], cfg.fs, 0)
#
#     cal3 = torch.stack(
#         (targets_mag.permute(0, 2, 1) * torch.cos(input_phase), targets_mag.permute(0, 2, 1) * torch.sin(input_phase)),
#         dim=1)
#     cal3_istft = torch.istft(
#         cal3.permute(0, 3, 2, 1),
#         n_fft=cfg.fft_len,
#         hop_length=cfg.win_inc,
#         win_length=cfg.win_len,
#         length=len(targets[0]),
#         return_complex=False,
#         window=torch.hann_window(cfg.win_len).to('cuda'))
#     cal3_istft = cal3_istft.cpu().detach().numpy()
#     metric3 = compute_metrics(targets[0], cal3_istft[0], cfg.fs, 0)     # 干净幅度加带噪相位

    cal4 = torch.stack(
        (out2_mag.permute(0, 2, 1) * torch.cos(input_phase), out2_mag.permute(0, 2, 1) * torch.sin(input_phase)),
        dim=1)
    cal4_istft = torch.istft(
        cal4.permute(0, 3, 2, 1),
        n_fft=cfg.fft_len,
        hop_length=cfg.win_inc,
        win_length=cfg.win_len,
        length=len(targets[0]),
        return_complex=False,
        window=torch.hann_window(cfg.win_len).to('cuda'))
    cal4_istft = cal4_istft.cpu().detach().numpy()
    metric4 = compute_metrics(targets[0], cal4_istft[0], cfg.fs, 0)     # 干净幅度加带噪相位


    file_name = 'utils/metric1.txt'
    with open(file_name, 'w') as file:
        file.write("{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n".format(
            metric1[0], metric1[1], metric1[2], metric1[3], metric1[4], metric1[5]
        ))

    # file_name2 = 'utils/metric2.txt'
    # with open(file_name2, 'w') as file:
    #     file.write("{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n".format(
    #         metric2[0], metric2[1], metric2[2], metric2[3], metric2[4], metric2[5]
    #     ))
    #
    # file_name3 = 'utils/metric3.txt'
    # with open(file_name3, 'w') as file:
    #     file.write("{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n".format(
    #         metric3[0], metric3[1], metric3[2], metric3[3], metric3[4], metric3[5]
    #     ))
    #
    file_name4 = 'utils/metric4.txt'
    with open(file_name4, 'w') as file:
        file.write("{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n".format(
            metric4[0], metric4[1], metric4[2], metric4[3], metric4[4], metric4[5]
        ))
