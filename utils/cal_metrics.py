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
    mag1, phase1 = torch.norm(zero_term, dim=-1) ** 2.0, torch.atan2(zero_term[..., -1], zero_term[..., 0])
    out1 = torch.stack((mag1 * torch.cos(phase1), mag1 * torch.sin(phase1)), dim=-1)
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

    targets_mag = torch.norm(targets_stft, dim=-1).to('cuda')

    res = out_term / c + torch.stack(
        (targets_mag.permute(0, 2, 1) * torch.cos(input_phase), targets_mag.permute(0, 2, 1) * torch.sin(input_phase)), dim=1)
    res_istft = torch.istft(
        res.permute(0, 3, 2, 1),
        n_fft=cfg.fft_len,
        hop_length=cfg.win_inc,
        win_length=cfg.win_len,
        length=len(targets[0]),
        return_complex=False,
        window=torch.hann_window(cfg.win_len).to('cuda'))
    res_istft = res_istft.cpu().detach().numpy()

    metric2 = compute_metrics(targets[0], res_istft[0], cfg.fs, 0)
