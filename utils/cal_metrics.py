import torch
import config as cfg
from utils.compute_metrics import compute_metrics


def cal_metrics(zero_term, updata_term, input_phase, targets, c):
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
    out1 = torch.stack((batch_spec_mag * torch.cos(batch_spec_phase),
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

# metric2
    updata_term = updata_term.permute(0, 3, 2, 1)
    batch_spec_mag, batch_spec_phase = torch.norm(updata_term, dim=-1) ** 2.0, \
        torch.atan2(updata_term[..., -1], updata_term[..., 0])
    updata_term = torch.stack((batch_spec_mag * torch.cos(batch_spec_phase),
                           batch_spec_mag * torch.sin(batch_spec_phase)), dim=-1)
    updata_term = updata_term.permute(0, 3, 2, 1)
    ##
    targets_mag = torch.norm(targets_stft, dim=-1).to('cuda')
    res = updata_term / c + torch.stack(
        (targets_mag.permute(0, 2, 1) * torch.cos(input_phase), targets_mag.permute(0, 2, 1) * torch.sin(input_phase)),
        dim=1)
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

    file_name = 'utils/metric1.txt'
    with open(file_name, 'a') as file:
        file.write("{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n".format(
            metric1[0], metric1[1], metric1[2], metric1[3], metric1[4], metric1[5]
        ))

    file_name2 = 'utils/metric2.txt'
    with open(file_name2, 'a') as file:
        file.write("{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n".format(
            metric2[0], metric2[1], metric2[2], metric2[3], metric2[4], metric2[5]
        ))
