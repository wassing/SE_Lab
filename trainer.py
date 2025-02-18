"""
Where the model is actually trained and validated
"""

import torch
import numpy as np
from matplotlib import pyplot as plt
import math

from torch import nn

import tools_for_model as tools
from tools_for_estimate import cal_pesq, cal_stoi, pesq_mos
import config as cfg
from utils.compute_metrics import compute_metrics


#######################################################################
#                             For train                               #
#######################################################################
# T-F masking
def model_train(model, optimizer, train_loader, DEVICE):
    # initialization
    train_loss = 0
    batch_num = 0

    # arr = []
    # train
    model.train()
    for inputs, targets in tools.Bar(train_loader):
        batch_num = batch_num + 1

        # to cuda
        inputs = inputs.float().to(DEVICE)
        targets = targets.float().to(DEVICE)

        _, _, outputs = model(inputs, targets)
        loss = model.loss(outputs, targets)
        # # if you want to check the scale of the loss
        # print('loss: {:.4}'.format(loss))

        optimizer.zero_grad()  # 清零模型参数的梯度
        loss.backward()
        optimizer.step()

        train_loss = train_loss + loss
    train_loss /= batch_num

    return train_loss


def model_perceptual_train(model, optimizer, train_loader, DEVICE):
    # initialization
    train_loss = 0
    train_main_loss = 0
    train_perceptual_loss = 0
    batch_num = 0

    # train
    model.train()
    for inputs, targets in tools.Bar(train_loader):
        batch_num += 1

        # to cuda
        inputs = inputs.float().to(DEVICE)
        targets = targets.float().to(DEVICE)

        real_spec, img_spec, outputs = model(inputs)
        main_loss = model.loss(outputs, targets)
        perceptual_loss = model.loss(outputs, targets, real_spec, img_spec, perceptual=True)

        # the constraint ratio 
        r1 = 1
        r2 = 1
        r3 = r1 + r2
        loss = (r1 * main_loss + r2 * perceptual_loss) / r3

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss
        train_main_loss += r1 * main_loss
        train_perceptual_loss += r2 * perceptual_loss
    train_loss /= batch_num
    train_main_loss /= batch_num
    train_perceptual_loss /= batch_num

    return train_loss, train_main_loss, train_perceptual_loss


def fullsubnet_train(model, optimizer, train_loader, DEVICE):
    # initialization
    train_loss = 0
    batch_num = 0

    # arr = []
    # train
    model.train()
    for inputs, targets in tools.Bar(train_loader):
        batch_num += 1

        # to cuda
        inputs = inputs.float().to(DEVICE)
        targets = targets.float().to(DEVICE)

        noisy_complex = tools.stft(inputs)
        clean_complex = tools.stft(targets)

        noisy_mag, _ = tools.mag_phase(noisy_complex)
        cIRM = tools.build_complex_ideal_ratio_mask(noisy_complex, clean_complex)

        cRM = model(noisy_mag)
        loss = model.loss(cIRM, cRM)
        # # if you want to check the scale of the loss
        # print('loss: {:.4}'.format(loss))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss
    train_loss /= batch_num

    return train_loss


# Spectral mapping
def dccrn_direct_train(model, optimizer, train_loader, DEVICE):
    # initialization
    train_loss = 0
    batch_num = 0

    # train
    model.train()
    for inputs, targets in tools.Bar(train_loader):
        batch_num += 1

        # to cuda
        inputs = inputs.float().to(DEVICE)
        targets = targets.float().to(DEVICE)

        output_real, target_real, output_imag, target_imag, _ = model(inputs, targets)
        real_loss = model.loss(output_real, target_real)
        imag_loss = model.loss(output_imag, target_imag)
        loss = (real_loss + imag_loss) / 2

        # # if you want to check the scale of the loss
        # print('loss: {:.4}'.format(loss))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss
    train_loss /= batch_num

    return train_loss


def crn_direct_train(model, optimizer, train_loader, DEVICE):
    # initialization
    train_loss = 0
    batch_num = 0

    # train
    model.train()
    for inputs, targets in tools.Bar(train_loader):
        batch_num += 1

        # to cuda
        inputs = inputs.float().to(DEVICE)
        targets = targets.float().to(DEVICE)

        output_mag, target_mag, _ = model(inputs, targets)
        loss = model.loss(output_mag, target_mag)

        # # if you want to check the scale of the loss
        # print('loss: {:.4}'.format(loss))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss
    train_loss /= batch_num

    return train_loss


def find_lr(model, trainloader, optimizer, criterion, init_value=1e-7, final_value=1e-1, beta=0.98):
    DEVICE = torch.device(cfg.DEVICE)
    num = len(trainloader) - 1
    mult = (final_value / init_value) ** (1 / num)
    lr = init_value
    optimizer.param_groups[0]['lr'] = lr
    avg_loss = 0.
    best_loss = 0.
    batch_num = 0
    losses = []
    log_lrs = []
    model.train()       # 加
    for inputs, labels in tools.Bar(trainloader):
        batch_num += 1
        # As before, get the loss for this mini-batch of inputs/outputs
        inputs, labels = inputs.float().to(DEVICE), labels.float().to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        # Compute the smoothed loss
        avg_loss = beta * avg_loss + (1 - beta) * loss.item()
        smoothed_loss = avg_loss / (1 - beta ** batch_num)
        # Stop if the loss is exploding
        if batch_num > 1 and smoothed_loss > 10 * best_loss:
            return log_lrs, losses, loss
        # Record the best loss

        if smoothed_loss < best_loss or batch_num == 1:
            best_loss = smoothed_loss
        # Store the values
        losses.append(smoothed_loss)
        log_lrs.append(math.log10(lr))

        # Do the SGD step
        loss.backward()
        optimizer.step()
        # Update the lr for the next step
        lr *= mult
        optimizer.param_groups[0]['lr'] = lr

        with open('lr_loss_data.txt', 'w') as f:
            for i in range(len(log_lrs)):
                f.write(f'{log_lrs[i]}, {losses[i]}\n')
    return log_lrs, losses, loss
def taylor_train(model, optimizer, train_loader, DEVICE):
    # log_lrs, loss, train_loss = find_lr(model, train_loader, optimizer, criterion=model.loss)
    # plt.plot(log_lrs[30:-30], loss[30:-30])
    # plt.savefig('learning_rate_vs_loss.png')
    train_loss = 0
    batch_num = 0
    gradient_norm = 5
    # batch accumulation parameter
    accum_iter = 1
    model.train()
    for inputs, targets in tools.Bar(train_loader):
        batch_num += 1
        # to cuda
        inputs = inputs.float().to(DEVICE)
        targets = targets.float().to(DEVICE)

        outputs = model(inputs)  # Taylor
        ###########################################################################
        smooth = nn.AvgPool1d(kernel_size=1, stride=1, padding=0)
        outputs1 = outputs.permute(0, 3, 2, 1)
        batch_target_stft = torch.stft(
            targets,
            n_fft=320,
            hop_length=cfg.win_inc,
            win_length=cfg.win_len,
            window=torch.hann_window(cfg.win_len).to(targets.device),
            return_complex=False)  # (B,F,T,2)
        # 压缩,转换
        batch_mix_mag, batch_mix_phase = torch.norm(batch_target_stft, dim=-1) ** 0.5, \
            torch.atan2(batch_target_stft[..., -1], batch_target_stft[..., 0])
        batch_target_stft = torch.stack((batch_mix_mag * torch.cos(batch_mix_phase),
                                      batch_mix_mag * torch.sin(batch_mix_phase)), dim=-1)
        batch_target_stft = batch_target_stft.permute(0, 3, 2, 1)  # (B,2,T,F)
        batch_spec_mag, batch_spec_phase = torch.norm(outputs1, dim=-1), \
            torch.atan2(outputs1[..., -1], outputs1[..., 0])

        corr = torch.tensor(np.load('harmonic_integrate_matrix.npy'), dtype=torch.float).unsqueeze(0).repeat(8, 1, 1).cuda()
        loc = torch.tensor(np.load('harmonic_loc.npy'), dtype=torch.float).unsqueeze(0).repeat(8, 1, 1).cuda()
        harmonic_out = torch.matmul(corr, batch_spec_mag)
        harmonic_clean = torch.matmul(corr, batch_mix_mag)
        value_out, position_out = torch.topk(harmonic_out, k=5, dim=1)
        value_clean, position_clean = torch.topk(harmonic_clean, k=5, dim=1)
        choosed_harmonic_out = torch.zeros(8, 161, 201).cuda()
        choosed_harmonic_clean = torch.zeros(8, 161, 201).cuda()
        for i in range(1):
            choose_out = smooth(position_out.to(torch.float)[:, i, :]).to(torch.long)
            # choose_out = choose_out.permute(0, 2, 1)
            # selected_out = torch.gather(loc, dim=1, index=choose_out)
            choosed_harmonic_out += loc[torch.arange(8).unsqueeze(1), choose_out].permute(0, 2, 1)

            choose_clean = smooth(position_clean.to(torch.float)[:, i, :]).to(torch.long)
            # choose_clean = choose_clean.permute(0, 2, 1)    # (8, 201, 1)
            # selected_clean = torch.gather(loc, dim=1, index=choose_clean)
            choosed_harmonic_clean += loc[torch.arange(8).unsqueeze(1), choose_clean].permute(0, 2, 1)
        choosed_result_out = (choosed_harmonic_out > 0).to(torch.float)
        choosed_result_clean = (choosed_harmonic_clean > 0).to(torch.float)
        ###########################################################################
        loss = model.loss(outputs, batch_target_stft, choosed_result_out, choosed_result_clean)
        train_loss += loss

        # scale the loss to the mean of the accumulated batch size
        loss = loss / accum_iter
        # # if you want to check the scale of the loss
        # print('loss: {:.4}'.format(loss))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_norm)
        has_nan_inf = 0
        for params in model.parameters():
            if params.requires_grad:
                has_nan_inf += torch.sum(torch.isnan(params.grad))
        if has_nan_inf > 0:
            print('nan or inf in gradient',has_nan_inf)
        if (batch_num % accum_iter == 0) or (batch_num == len(train_loader)):
            optimizer.step()
            optimizer.zero_grad()
    train_loss /= batch_num

    return train_loss


#######################################################################
#                           For validation                            #
#######################################################################
# T-F masking
def model_validate(model, validation_loader, writer, dir_to_save, epoch, DEVICE):
    # initialization
    validation_loss = 0
    batch_num = 0

    avg_pesq = 0
    avg_stoi = 0

    # for record the score each samples
    f_score = open(dir_to_save + '/Epoch_' + '%d_SCORES' % epoch, 'a')

    model.eval()
    with torch.no_grad():
        for inputs, targets in tools.Bar(validation_loader):
            batch_num += 1

            # to cuda
            inputs = inputs.float().to(DEVICE)
            targets = targets.float().to(DEVICE)

            _, _, outputs = model(inputs, targets)
            loss = model.loss(outputs, targets)

            validation_loss += loss

            # estimate the output speech with pesq and stoi
            estimated_wavs = outputs.cpu().detach().numpy()
            clean_wavs = targets.cpu().detach().numpy()

            pesq = cal_pesq(estimated_wavs, clean_wavs)
            stoi = cal_stoi(estimated_wavs, clean_wavs)

            # pesq: 0.1 better / stoi: 0.01 better
            for i in range(len(pesq)):
                f_score.write('PESQ {:.6f} | STOI {:.6f}\n'.format(pesq[i], stoi[i]))

            # reshape for sum
            pesq = np.reshape(pesq, (1, -1))
            stoi = np.reshape(stoi, (1, -1))

            avg_pesq += sum(pesq[0]) / len(inputs)
            avg_stoi += sum(stoi[0]) / len(inputs)
        # save the samples to tensorboard
        if epoch % 10 == 0:
            writer.log_wav(inputs[0], targets[0], outputs[0], epoch)

        validation_loss /= batch_num
        avg_pesq /= batch_num
        avg_stoi /= batch_num

        return validation_loss, avg_pesq, avg_stoi


def model_perceptual_validate(model, validation_loader, writer, dir_to_save, epoch, DEVICE):
    # initialization
    validation_loss = 0
    validation_main_loss = 0
    validation_perceptual_loss = 0
    batch_num = 0

    avg_pesq = 0
    avg_stoi = 0

    # for record the score each samples
    f_score = open(dir_to_save + '/Epoch_' + '%d_SCORES' % epoch, 'a')

    model.eval()
    with torch.no_grad():
        for inputs, targets in tools.Bar(validation_loader):
            batch_num += 1

            # to cuda
            inputs = inputs.float().to(DEVICE)
            targets = targets.float().to(DEVICE)

            real_spec, img_spec, outputs = model(inputs)
            main_loss = model.loss(outputs, targets)
            perceptual_loss = model.loss(outputs, targets, real_spec, img_spec, perceptual=True)

            # the constraint ratio
            r1 = 1
            r2 = 1
            r3 = r1 + r2
            loss = (r1 * main_loss + r2 * perceptual_loss) / r3

            validation_loss += loss
            validation_main_loss += r1 * main_loss
            validation_perceptual_loss += r2 * perceptual_loss

            # estimate the output speech with pesq and stoi
            estimated_wavs = outputs.cpu().detach().numpy()
            clean_wavs = targets.cpu().detach().numpy()

            pesq = cal_pesq(estimated_wavs, clean_wavs)
            stoi = cal_stoi(estimated_wavs, clean_wavs)

            # pesq: 0.1 better / stoi: 0.01 better
            for i in range(len(pesq)):
                f_score.write('PESQ {:.6f} | STOI {:.6f}\n'.format(pesq[i], stoi[i]))

            # reshape for sum
            pesq = np.reshape(pesq, (1, -1))
            stoi = np.reshape(stoi, (1, -1))

            avg_pesq += sum(pesq[0]) / len(inputs)
            avg_stoi += sum(stoi[0]) / len(inputs)

        # save the samples to tensorboard
        if epoch % 10 == 0:
            writer.log_wav(inputs[0], targets[0], outputs[0], epoch)

        validation_loss /= batch_num
        validation_main_loss /= batch_num
        validation_perceptual_loss /= batch_num
        avg_pesq /= batch_num
        avg_stoi /= batch_num

        return validation_loss, validation_main_loss, validation_perceptual_loss, avg_pesq, avg_stoi


def fullsubnet_validate(model, validation_loader, writer, dir_to_save, epoch, DEVICE):
    # initialization
    validation_loss = 0
    batch_num = 0

    avg_pesq = 0
    avg_stoi = 0

    # for record the score each samples
    f_score = open(dir_to_save + '/Epoch_' + '%d_SCORES' % epoch, 'a')

    model.eval()
    with torch.no_grad():
        for inputs, targets in tools.Bar(validation_loader):
            batch_num += 1

            # to cuda
            inputs = inputs.float().to(DEVICE)
            targets = targets.float().to(DEVICE)

            noisy_complex = tools.stft(inputs)
            clean_complex = tools.stft(targets)

            noisy_mag, _ = tools.mag_phase(noisy_complex)
            cIRM = tools.build_complex_ideal_ratio_mask(noisy_complex, clean_complex)

            cRM = model(noisy_mag)
            loss = model.loss(cIRM, cRM)

            validation_loss += loss

            # estimate the output speech with pesq and stoi
            cRM = tools.decompress_cIRM(cRM)
            enhanced_real = cRM[..., 0] * noisy_complex.real - cRM[..., 1] * noisy_complex.imag
            enhanced_imag = cRM[..., 1] * noisy_complex.real + cRM[..., 0] * noisy_complex.imag
            enhanced_complex = torch.stack((enhanced_real, enhanced_imag), dim=-1)
            enhanced_outputs = tools.istft(enhanced_complex, length=inputs.size(-1))

            estimated_wavs = enhanced_outputs.cpu().detach().numpy()
            clean_wavs = targets.cpu().detach().numpy()

            pesq = cal_pesq(estimated_wavs, clean_wavs)
            stoi = cal_stoi(estimated_wavs, clean_wavs)

            # pesq: 0.1 better / stoi: 0.01 better
            for i in range(len(pesq)):
                f_score.write('PESQ {:.6f} | STOI {:.6f}\n'.format(pesq[i], stoi[i]))

            # reshape for sum
            pesq = np.reshape(pesq, (1, -1))
            stoi = np.reshape(stoi, (1, -1))

            avg_pesq += sum(pesq[0]) / len(inputs)
            avg_stoi += sum(stoi[0]) / len(inputs)

        # save the samples to tensorboard
        if epoch % 10 == 0:
            writer.log_wav(inputs[0], targets[0], enhanced_outputs[0], epoch)

        validation_loss /= batch_num
        avg_pesq /= batch_num
        avg_stoi /= batch_num

        return validation_loss, avg_pesq, avg_stoi


# Spectral mapping
def dccrn_direct_validate(model, validation_loader, writer, dir_to_save, epoch, DEVICE):
    # initialization
    validation_loss = 0
    batch_num = 0

    avg_pesq = 0
    avg_stoi = 0

    # for record the score each samples
    f_score = open(dir_to_save + '/Epoch_' + '%d_SCORES' % epoch, 'a')

    model.eval()
    with torch.no_grad():
        for inputs, targets in tools.Bar(validation_loader):
            batch_num += 1

            # to cuda
            inputs = inputs.float().to(DEVICE)
            targets = targets.float().to(DEVICE)

            output_real, target_real, output_imag, target_imag, outputs = model(inputs, targets)
            real_loss = model.loss(output_real, target_real)
            imag_loss = model.loss(output_imag, target_imag)
            loss = (real_loss + imag_loss) / 2

            validation_loss += loss

            # estimate the output speech with pesq and stoi
            estimated_wavs = outputs.cpu().detach().numpy()
            clean_wavs = targets.cpu().detach().numpy()

            pesq = cal_pesq(estimated_wavs, clean_wavs)
            stoi = cal_stoi(estimated_wavs, clean_wavs)

            # pesq: 0.1 better / stoi: 0.01 better
            for i in range(len(pesq)):
                f_score.write('PESQ {:.6f} | STOI {:.6f}\n'.format(pesq[i], stoi[i]))

            # reshape for sum
            pesq = np.reshape(pesq, (1, -1))
            stoi = np.reshape(stoi, (1, -1))

            avg_pesq += sum(pesq[0]) / len(inputs)
            avg_stoi += sum(stoi[0]) / len(inputs)

        # save the samples to tensorboard
        if epoch % 10 == 0:
            writer.log_wav(inputs[0], targets[0], outputs[0], epoch)

        validation_loss /= batch_num
        avg_pesq /= batch_num
        avg_stoi /= batch_num

        return validation_loss, avg_pesq, avg_stoi


def crn_direct_validate(model, validation_loader, writer, dir_to_save, epoch, DEVICE):
    # initialization
    validation_loss = 0
    batch_num = 0

    avg_pesq = 0
    avg_stoi = 0

    # for record the score each samples
    f_score = open(dir_to_save + '/Epoch_' + '%d_SCORES' % epoch, 'a')

    model.eval()
    with torch.no_grad():
        for inputs, targets in tools.Bar(validation_loader):
            batch_num += 1

            # to cuda
            inputs = inputs.float().to(DEVICE)
            targets = targets.float().to(DEVICE)

            output_mag, target_mag, outputs = model(inputs, targets)
            loss = model.loss(output_mag, target_mag)

            validation_loss += loss

            # estimate the output speech with pesq and stoi
            estimated_wavs = outputs.cpu().detach().numpy()
            clean_wavs = targets.cpu().detach().numpy()

            pesq = cal_pesq(estimated_wavs, clean_wavs)
            stoi = cal_stoi(estimated_wavs, clean_wavs)

            # pesq: 0.1 better / stoi: 0.01 better
            for i in range(len(pesq)):
                f_score.write('PESQ {:.6f} | STOI {:.6f}\n'.format(pesq[i], stoi[i]))

            # reshape for sum
            pesq = np.reshape(pesq, (1, -1))
            stoi = np.reshape(stoi, (1, -1))

            avg_pesq += sum(pesq[0]) / len(inputs)
            avg_stoi += sum(stoi[0]) / len(inputs)

        # save the samples to tensorboard
        if epoch % 10 == 0:
            writer.log_wav(inputs[0], targets[0], outputs[0], epoch)

        validation_loss /= batch_num
        avg_pesq /= batch_num
        avg_stoi /= batch_num

        return validation_loss, avg_pesq, avg_stoi


def taylor_validate(model, validation_loader, writer, dir_to_save, epoch, DEVICE):
    # initialization
    validation_loss = 0
    batch_num = 0
    avg_pesq = 0.
    avg_stoi = 0
    metrics_total = np.zeros(6)
    f_score = open(dir_to_save + '/Epoch_' + '%d_SCORES' % epoch, 'a')
    model.eval()
    with torch.no_grad():
        for inputs, targets in tools.Bar(validation_loader):
            batch_num = batch_num + 1

            # to cuda
            inputs = inputs.float().to(DEVICE)
            targets = targets.float().to(DEVICE)

            c = torch.sqrt(len(inputs[0]) / torch.sum(inputs[0] ** 2.0)).to(DEVICE)
            inputs = inputs * c
            targets = targets * c
            outputs = model(inputs)

            # loss = model.loss(outputs, targets)
            loss = 0

            # 特征恢复
            outputs = outputs.permute(0, 3, 2, 1)
            batch_spec_mag, batch_spec_phase = torch.norm(outputs, dim=-1) ** 2.0, \
                torch.atan2(outputs[..., -1], outputs[..., 0])
            outputs = torch.stack((batch_spec_mag * torch.cos(batch_spec_phase),
                                    batch_spec_mag * torch.sin(batch_spec_phase)), dim=-1)

            validation_loss = validation_loss + loss
            outputs_wav = torch.istft(
                outputs,
                n_fft=cfg.fft_len,
                hop_length=cfg.win_inc,
                win_length=cfg.win_len,
                length=len(inputs[0]),
                return_complex=False,
                window=torch.hann_window(cfg.win_len).to(inputs.device))
            inputs = inputs / c
            outputs_wav = outputs_wav / c
            targets = targets / c

            # estimate the output speech with pesq and stoi
            estimated_wavs = outputs_wav.cpu().detach().numpy()
            clean_wavs = targets.cpu().detach().numpy()

            pesq = pesq_mos(estimated_wavs, clean_wavs)
            stoi = cal_stoi(estimated_wavs, clean_wavs)
            # pesq: 0.1 better / stoi: 0.01 better
            for i in range(len(pesq)):
                f_score.write('PESQ {:.6f} | STOI {:.6f}\n'.format(pesq[i], stoi[i]))

            # reshape for sum
            pesq = np.reshape(pesq, (1, -1))
            stoi = np.reshape(stoi, (1, -1))

            avg_pesq = avg_pesq + sum(pesq[0]) / len(inputs)
            avg_stoi = avg_stoi + sum(stoi[0]) / len(inputs)
            metrics = compute_metrics(clean_wavs[0], estimated_wavs[0], cfg.fs, 0)
            metrics = np.array(metrics)
            metrics_total = metrics_total + metrics
        # save the samples to tensorboard
        if epoch % 10 == 0:
            writer.log_wav(inputs[0], targets[0], estimated_wavs[0], epoch)

        validation_loss /= batch_num
        avg_pesq /= batch_num
        avg_stoi /= batch_num
        metrics_avg = metrics_total / batch_num
        return validation_loss, avg_pesq, avg_stoi, metrics_avg
