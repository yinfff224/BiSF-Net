#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from datetime import datetime, timedelta
from BiSF_UIE_arch import BiSFNet
import time
import lpips

from utils import *
import os
import json
import networks
import torch.backends.cudnn as cudnn
import pytorch_ssim


class BiSFModel(object):

    def __init__(self, params, trainable):
        """Initialize the model."""
        self.p = params
        self.trainable = trainable
        self._compile()
        self.top_models = []

    def _compile(self):
        """Build the network, losses, optimizer and scheduler."""
        self.model = BiSFNet()
        if self.trainable:
            self.optim = Adam(self.model.parameters(),
                              lr=self.p.learning_rate,
                              betas=self.p.adam[:2],
                              eps=self.p.adam[2])
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optim, T_0=50, T_mult=50)

        self.L1 = nn.L1Loss()
        self.L2 = nn.MSELoss()
        self.use_cuda = torch.cuda.is_available() and self.p.cuda
        if self.use_cuda:
            self.model = self.model.cuda()
            if self.trainable:
                self.L1 = self.L1.cuda()
                self.L2 = self.L2.cuda()
        self.model = torch.nn.DataParallel(self.model)

        self.lpips_model = lpips.LPIPS(net='alex')
        if self.use_cuda:
            self.lpips_model = self.lpips_model.cuda()
        self.lpips_model.eval()
        for param in self.lpips_model.parameters():
            param.requires_grad = False

    def _print_params(self):
        """Print the training hyper-parameters."""
        print('Training parameters: ')
        self.p.cuda = self.use_cuda
        param_dict = vars(self.p)
        pretty = lambda x: x.replace('_', ' ').capitalize()
        print('\n'.join('  {} = {}'.format(pretty(k), str(v)) for k, v in param_dict.items()))
        print()

    def save_model(self, epoch, stats, first=False):
        """Save checkpoints, keeping the best-PSNR models."""
        if first:
            ckpt_dir_name = f'{datetime.now():{self.p.dataset_name}-%m%d-%H%M}'
            if self.p.ckpt_overwrite:
                ckpt_dir_name = self.p.dataset_name
            self.ckpt_dir = os.path.join(self.p.ckpt_save_path, ckpt_dir_name)
            if not os.path.isdir(self.p.ckpt_save_path):
                os.mkdir(self.p.ckpt_save_path)
            if not os.path.isdir(self.ckpt_dir):
                os.mkdir(self.ckpt_dir)

        current_psnr = stats['valid_psnr'][epoch]
        current_ssim = stats['valid_ssim'][epoch]
        current_lpips = stats['valid_lpips'][epoch]
        current_model_filename = f'BiSF-Net-epoch{epoch + 1}-psnr{current_psnr:.5f}-ssim{current_ssim:.4f}-lpips{current_lpips:.4f}.pt'

        current_model_path = os.path.join(self.ckpt_dir, current_model_filename)
        torch.save(self.model.state_dict(), current_model_path)

        if len(self.top_models) < 5:
            self.top_models.append((current_psnr, current_model_filename))
        else:
            min_psnr, min_psnr_model_filename = min(self.top_models, key=lambda x: x[0])
            if current_psnr > min_psnr:
                self.top_models.remove((min_psnr, min_psnr_model_filename))
                self.top_models.append((current_psnr, current_model_filename))
                os.remove(os.path.join(self.ckpt_dir, min_psnr_model_filename))
                print(f'Removed: {min_psnr_model_filename}')
            else:
                os.remove(current_model_path)
                print(f'Removed: {current_model_filename}')

        print(f'Saved model with PSNR {current_psnr:.5f}: {current_model_filename}')
        fname_dict = '{}/BiSF-Net-stats.json'.format(self.ckpt_dir)
        with open(fname_dict, 'w') as fp:
            json.dump(stats, fp, indent=2)

    def load_model(self, ckpt_fname):
        """Load model weights from a checkpoint file."""
        print('Loading checkpoint from: {}'.format(ckpt_fname))
        if self.use_cuda:
            self.model.load_state_dict(torch.load(ckpt_fname))
        else:
            self.model.load_state_dict(torch.load(ckpt_fname, map_location='cpu'))

    def _on_epoch_end(self, stats, train_loss, epoch, epoch_start, valid_loader, train_start, total_epochs):
        """Track statistics and save checkpoints after each epoch."""
        print('\rEvaluating on validation set... ', end='')
        epoch_time = time_elapsed_since(epoch_start)[0]
        valid_loss, valid_time, valid_psnr, valid_ssim, valid_lpips = self.eval(valid_loader)
        show_on_epoch_end(epoch_time, valid_time, valid_loss, valid_psnr)
        print(f"  Validation SSIM: {valid_ssim:.4f}")
        print(f"  Validation LPIPS: {valid_lpips:.4f}")

        self.scheduler.step()

        stats['train_loss'].append(train_loss)
        stats['valid_loss'].append(valid_loss)
        stats['valid_psnr'].append(valid_psnr)
        stats['valid_ssim'].append(valid_ssim)
        stats['valid_lpips'].append(valid_lpips)
        self.save_model(epoch, stats, epoch == 0)

        if self.p.plot_stats:
            plot_per_epoch(self.ckpt_dir, 'Validation loss', stats['valid_loss'], 'L1 loss')
            plot_per_epoch(self.ckpt_dir, 'Validation PSNR', stats['valid_psnr'], 'PSNR (dB)')
            plot_per_epoch(self.ckpt_dir, 'Validation SSIM', stats['valid_ssim'], 'SSIM')
            plot_per_epoch(self.ckpt_dir, 'Validation LPIPS', stats['valid_lpips'], 'LPIPS')

        elapsed_epochs = epoch + 1
        remaining_epochs = total_epochs - elapsed_epochs
        elapsed_time = (datetime.now() - train_start).total_seconds()
        avg_epoch_time = elapsed_time / elapsed_epochs
        estimated_remaining_time = remaining_epochs * avg_epoch_time
        estimated_end_time = train_start + timedelta(seconds=elapsed_time + estimated_remaining_time)
        print(f"  Completed {elapsed_epochs}/{total_epochs} epochs")
        print(f"  Estimated finish time: {estimated_end_time.strftime('%Y-%m-%d %H:%M:%S')}")

    @torch.no_grad()
    def eval(self, valid_loader):
        """Evaluate the model on the validation set."""
        self.model.train(False)
        valid_start = datetime.now()
        loss_meter = AvgMeter()
        psnr_meter = AvgMeter()
        ssim_meter = AvgMeter()
        lpips_meter = AvgMeter()

        for batch_idx, (source, target1, degrad_name) in enumerate(valid_loader):
            if self.use_cuda:
                source = source.cuda()
                target1 = target1.cuda()

            final_result, final_result_down = self.model(source)

            loss = self.L1(final_result, target1)
            loss_meter.update(loss.item())
            final_result_cpu = final_result.cpu()
            target1_cpu = target1.cpu()
            psnr_val = psnr(final_result_cpu[0], target1_cpu[0]).item()
            psnr_meter.update(psnr_val)
            ssim_val = pytorch_ssim.ssim(final_result, target1).item()
            ssim_meter.update(ssim_val)

            lpips_val = self.lpips_model(final_result, target1).item()
            lpips_meter.update(lpips_val)

        valid_loss = loss_meter.avg
        valid_time = time_elapsed_since(valid_start)[0]
        psnr_avg = psnr_meter.avg
        ssim_avg = ssim_meter.avg
        lpips_avg = lpips_meter.avg
        return valid_loss, valid_time, psnr_avg, ssim_avg, lpips_avg

    def train(self, train_loader, valid_loader):
        """Main training loop."""
        self.model.train(True)
        if self.p.ckpt_load_path is not None:
            print('Loading pretrained model')
            print(self.p.ckpt_load_path)
            self.model.load_state_dict(torch.load(self.p.ckpt_load_path), strict=False)
            print('Pretrained model loaded.')
        self._print_params()
        num_batches = len(train_loader)
        assert num_batches % self.p.report_interval == 0, 'report interval must divide the number of batches'

        stats = {'train_loss': [], 'valid_loss': [], 'valid_psnr': [], 'valid_ssim': [], 'valid_lpips': []}

        VGG = networks.VGG19(init_weights='./pretrained/vgg19.pth', feature_mode=True)
        if self.use_cuda:
            VGG = VGG.cuda()
        VGG.eval()
        for param in VGG.parameters():
            param.requires_grad = False

        train_start = datetime.now()
        total_epochs = self.p.nb_epochs
        print(f"Training started at: {train_start.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total epochs: {total_epochs}")

        for epoch in range(total_epochs):
            print(f'\nEpoch {epoch + 1}/{total_epochs}')
            epoch_start = datetime.now()
            train_loss_meter = AvgMeter()
            loss_meter = AvgMeter()
            time_meter = AvgMeter()

            for batch_idx, (source, target) in enumerate(train_loader):
                batch_start = datetime.now()
                progress_bar(batch_idx, num_batches, self.p.report_interval, loss_meter.val)
                if self.use_cuda:
                    source = source.cuda()
                    target = target.cuda()

                final_result, final_result_down = self.model(source)

                scale = 0.5

                # ==============================================
                #α
                loss_l1 = 2 * F.smooth_l1_loss(final_result, target)
                #β
                loss_l1down = 0.3 * F.smooth_l1_loss(final_result_down,F.interpolate(target, scale_factor=scale, mode='bilinear'))
                result_feature = VGG(final_result)
                target_feature = VGG(target)
                #ε
                loss_per = 0.005 * self.L2(result_feature, target_feature)
                #γ
                loss_ssim = 0.05 * (1 - pytorch_ssim.ssim(final_result, target))
                #δ
                loss_ssimdown = 0.0001*  (1 - pytorch_ssim.ssim(final_result_down,F.interpolate(target, scale_factor=scale,mode='bilinear')))
                #θ
                loss_lpips = 0.05 * self.lpips_model(final_result, target).mean()
                loss_final = loss_l1 + loss_ssim + loss_per + loss_l1down + loss_ssimdown + loss_lpips
                # =============================================

                loss_meter.update(loss_final.item())
                self.optim.zero_grad()
                loss_final.backward()
                self.optim.step()

                time_meter.update(time_elapsed_since(batch_start)[1])
                if (batch_idx + 1) % self.p.report_interval == 0 and batch_idx:
                    show_on_report(batch_idx, num_batches, loss_meter.avg, time_meter.avg)
                    train_loss_meter.update(loss_meter.avg)
                    loss_meter.reset()
                    time_meter.reset()

                print("Total loss:", loss_final.item(), "L1 loss:", loss_l1.item(), "SSIM loss:", loss_ssim.item())

            self._on_epoch_end(stats, train_loss_meter.avg, epoch, epoch_start, valid_loader, train_start, total_epochs)
            train_loss_meter.reset()

        train_elapsed = time_elapsed_since(train_start)[0]
        print(f'Training finished! Total time: {train_elapsed}\n')