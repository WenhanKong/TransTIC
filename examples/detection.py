# Copyright (c) 2021-2022, InterDigital Communications, Inc
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted (subject to the limitations in the disclaimer
# below) provided that the following conditions are met:

# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the name of InterDigital Communications, Inc nor the names of its
#   contributors may be used to endorse or promote products derived from this
#   software without specific prior written permission.

# NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
# THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
# CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT
# NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
# OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
# OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
# ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from cmath import exp
import tqdm
import argparse
import math
import random
import shutil
import sys
import os
import time
import logging
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torchvision import transforms

from collections import OrderedDict
import pickle

from compressai.zoo import image_models
from utils.lora_utils import build_lora_config

import yaml

## General
from detectron2.config import get_cfg
from detectron2.layers import ShapeSpec
from detectron2.modeling.backbone.fpn import build_resnet_fpn_backbone
from utils.dataloader import MSCOCO, Kodak

## Test
from detectron2.evaluation import COCOEvaluator
from detectron2.data.datasets import register_coco_instances
from detectron2.data import build_detection_test_loader
from detectron2.data.detection_utils import read_image

from contextlib import ExitStack, contextmanager
from utils.predictor import ModPredictor
from utils.alignment import Alignment


## Function for model to eval
@contextmanager
def inference_context(model):
    training_mode = model.training
    model.eval()
    yield
    model.train(training_mode)


class RateDistortionLoss(nn.Module):
    """Custom rate distortion loss with a Lagrangian parameter."""

    def __init__(self, lmbda=1e-2):
        super().__init__()
        self.mse = nn.MSELoss()
        self.lmbda = lmbda
    
    def psnr(self, output, target):
        mse = torch.mean((output - target) ** 2)
        if(mse == 0):
            return 100
        max_pixel = 1.
        psnr = 10 * torch.log10(max_pixel / mse)
        return torch.mean(psnr)

    def forward(self, output, target, mask=None):
        N, _, H, W = target.size()
        out = {}
        num_pixels = N * H * W
        mse_weight = None
        mask_focus = None

        out["bpp_loss"] = sum(
            (torch.log(likelihoods).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output["likelihoods"].values()
        )
        
        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            if mask.shape[2:] != target.shape[2:]:
                mask = torch.nn.functional.interpolate(
                    mask, size=(H, W), mode="bilinear", align_corners=False
                )
            mask = mask.clamp_min(0.0)
            mask_focus = mask.flatten(2).mean(-1).view(N, 1, 1, 1).clamp_min(1e-6)
            mse_weight = mask / mask_focus

        if mse_weight is not None:
            mse = ((output["x_hat"] - target) ** 2 * mse_weight).sum() / mse_weight.sum()
            out["mse_loss"] = mse
            out["bpp_loss"] = out["bpp_loss"] * mask_focus.mean().detach()
        else:
            out["mse_loss"] = self.mse(output["x_hat"], target)
        
        out["rdloss"] = self.lmbda * 255**2 * out["mse_loss"] + out["bpp_loss"]
        
        out["psnr"] = self.psnr(torch.clamp(output["x_hat"],0,1), target)
        return out


class MaskDistillationLoss(nn.Module):
    """Mask distillation loss combining Dice and BCE for mask consistency."""
    
    def __init__(self, use_dice=True, use_bce=True):
        super().__init__()
        self.use_dice = use_dice
        self.use_bce = use_bce
        if self.use_bce:
            self.bce = nn.BCELoss()
    
    def dice_loss(self, pred, target):
        """Compute Dice loss for region overlap."""
        smooth = 1.0
        pred_flat = pred.reshape(-1)
        target_flat = target.reshape(-1)
        intersection = (pred_flat * target_flat).sum()
        return 1 - (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    
    def forward(self, pred_mask, target_mask):
        """
        Args:
            pred_mask: predicted soft mask [B, 1, H, W]
            target_mask: target soft mask [B, 1, H, W]
        """
        pred_mask = pred_mask.clamp(0.0, 1.0)
        target_mask = target_mask.clamp(0.0, 1.0)
        loss = 0.
        if self.use_dice:
            loss += self.dice_loss(pred_mask, target_mask)
        if self.use_bce:
            loss += self.bce(pred_mask, target_mask.detach())
        return loss


class TaskLoss(nn.Module):
    def __init__(self, cfg, device) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.task_net = build_resnet_fpn_backbone(cfg, ShapeSpec(channels=3))
        checkpoint = OrderedDict()
        with open(cfg.MODEL.WEIGHTS, 'rb') as f:
            FPN_ckpt = pickle.load(f)
            for k, v in FPN_ckpt['model'].items():
                if 'backbone' in k:
                    checkpoint['.'.join(k.split('.')[1:])] = torch.from_numpy(v)
        self.task_net.load_state_dict(checkpoint, strict=True)
        self.task_net = self.task_net.to(device)
        for k, p in self.task_net.named_parameters():
            p.requires_grad = False
        self.task_net.eval()
        self.align = Alignment(divisor=32).to(device)
        self.pixel_mean = torch.Tensor([103.530, 116.280, 123.675]).view(-1, 1, 1).to(device)
        self.mask_keys = ["p2", "p3", "p4", "p5", "p6"]

    def _build_mask(self, feat_dict, spatial_hw, detach=False):
        H, W = spatial_hw
        masks = []
        for key in self.mask_keys:
            feat = feat_dict[key]
            mag = feat.abs().mean(dim=1, keepdim=True)
            mag = F.interpolate(mag, size=(H, W), mode="bilinear", align_corners=False)
            masks.append(mag)
        mask = torch.stack(masks).sum(0)
        mask = mask - mask.amin(dim=(2, 3), keepdim=True)
        mask = mask / (mask.amax(dim=(2, 3), keepdim=True) + 1e-6)
        mask = mask.clamp(0.0, 1.0)
        if detach:
            mask = mask.detach()
        return mask

    def forward(self, output, d, train_mode=False, return_masks=False):
        with torch.no_grad():
            ## Ground truth for perceptual loss
            d = d.flip(1).mul(255)
            d = d - self.pixel_mean
            if not train_mode:
                d = self.align.align(d)
            gt_out = self.task_net(d)
        
        x_hat = torch.clamp(output["x_hat"], 0, 1)
        x_hat = x_hat.flip(1).mul(255)
        x_hat = x_hat - self.pixel_mean
        if not train_mode:
            x_hat = self.align.align(x_hat)
        task_net_out = self.task_net(x_hat)

        feat_losses = []
        for key in self.mask_keys:
            feat_losses.append(nn.MSELoss(reduction="mean")(gt_out[key], task_net_out[key]))
        feat_loss = sum(feat_losses) / len(feat_losses)

        result = {"feat_loss": feat_loss}
        if return_masks:
            spatial_hw = (output["x_hat"].shape[2], output["x_hat"].shape[3])
            result["teacher_mask"] = self._build_mask(gt_out, spatial_hw, detach=True)
            result["student_mask"] = self._build_mask(task_net_out, spatial_hw, detach=False)
        return result


class AverageMeter:
    """Compute running average."""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class CustomDataParallel(nn.DataParallel):
    """Custom DataParallel to access the module methods."""

    def __getattr__(self, key):
        try:
            return super().__getattr__(key)
        except AttributeError:
            return getattr(self.module, key)


def init(args):
    base_dir = f'{args.root}/{args.exp_name}/{args.quality_level}/'
    os.makedirs(base_dir, exist_ok=True)
    return base_dir


def setup_logger(log_dir):
    log_formatter = logging.Formatter("%(asctime)s [%(levelname)-5.5s]  %(message)s")
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    log_file_handler = logging.FileHandler(log_dir, encoding='utf-8')
    log_file_handler.setFormatter(log_formatter)
    root_logger.addHandler(log_file_handler)

    log_stream_handler = logging.StreamHandler(sys.stdout)
    log_stream_handler.setFormatter(log_formatter)
    root_logger.addHandler(log_stream_handler)

    logging.info('Logging file is %s' % log_dir)


def configure_optimizers(net, args):
    """Set optimizer for only the parameters for propmts"""

    if args.TRANSFER_TYPE == "prompt":
        parameters = {
        k
        for k, p in net.named_parameters()
        if "prompt" in k
    }
    elif args.TRANSFER_TYPE == "lora":
        parameters = {
        k
        for k, p in net.named_parameters()
        if "lora_A" in k or "lora_B" in k
    }


    params_dict = dict(net.named_parameters())

    optimizer = optim.Adam(
        (params_dict[n] for n in sorted(parameters)),
        lr=args.learning_rate,
    )

    return optimizer


def train_one_epoch(train_dataloader, optimizer, model, criterion_rd, criterion_task, criterion_mask, lmbda, args):
    model.train()
    device = next(model.parameters()).device
    tqdm_emu = tqdm.tqdm(enumerate(train_dataloader), total=len(train_dataloader), leave=False)
    for i, d in tqdm_emu:
        d = d.to(device)

        optimizer.zero_grad()

        out_net = model(d)

        need_masks = bool(criterion_mask) or getattr(args, "USE_MASK_WEIGHTED_RD", False)
        task_out = criterion_task(out_net, d, train_mode=True, return_masks=need_masks)
        perc_loss = task_out["feat_loss"]
        teacher_mask = task_out.get("teacher_mask")
        student_mask = task_out.get("student_mask")

        if teacher_mask is not None and getattr(args, "USE_MASK_WEIGHTED_RD", False):
            out_criterion = criterion_rd(out_net, d, mask=teacher_mask)
        else:
            out_criterion = criterion_rd(out_net, d)
        
        # Total loss computation
        total_loss = perc_loss + lmbda * out_criterion['bpp_loss']
        
        # Add mask distillation loss if enabled
        mask_loss_value = None
        if criterion_mask is not None and student_mask is not None and teacher_mask is not None and getattr(args, "MASK_BETA", 0.0) > 0:
            mask_loss_value = criterion_mask(student_mask, teacher_mask)
            total_loss = total_loss + args.MASK_BETA * mask_loss_value
        
        base_txt = f'[{i*len(d)}/{len(train_dataloader.dataset)}] | Loss: {total_loss.item():.3f} | Distortion: {perc_loss.item():.5f} | Bpp: {out_criterion["bpp_loss"].item():.4f}'
        if mask_loss_value is not None:
            base_txt += f' | Mask: {mask_loss_value.item():.4f}'
        
        total_loss.backward()
        optimizer.step()

        tqdm_emu.set_postfix_str(base_txt, refresh=True)



def validation_epoch(epoch, val_dataloader, model, criterion_rd, criterion_task, lmbda, args, criterion_mask=None):
    model.eval()
    device = next(model.parameters()).device

    bpp_loss = AverageMeter()
    mse_loss = AverageMeter()
    psnr = AverageMeter()
    percloss = AverageMeter()
    totalloss = AverageMeter()

    with torch.no_grad():
        tqdm_meter = tqdm.tqdm(enumerate(val_dataloader),leave=False, total=len(val_dataloader))
        for i, d in tqdm_meter:
            align = Alignment(divisor=256, mode='resize').to(device)

            d = d.to(device)
            align_d = align.align(d)

            out_net = model(align_d)
            out_net['x_hat'] = align.resume(out_net['x_hat']).clamp_(0, 1)
            
            need_masks = bool(criterion_mask) or getattr(args, "USE_MASK_WEIGHTED_RD", False)
            task_out = criterion_task(out_net, d, return_masks=need_masks)
            perc_loss = task_out["feat_loss"]
            teacher_mask = task_out.get("teacher_mask")

            if teacher_mask is not None and getattr(args, "USE_MASK_WEIGHTED_RD", False):
                out_criterion = criterion_rd(out_net, d, mask=teacher_mask)
            else:
                out_criterion = criterion_rd(out_net, d)
            
            total_loss = perc_loss + lmbda * out_criterion['bpp_loss']
            if criterion_mask is not None and task_out.get("student_mask") is not None and teacher_mask is not None and getattr(args, "MASK_BETA", 0.0) > 0:
                mask_loss_value = criterion_mask(task_out["student_mask"], teacher_mask)
                total_loss = total_loss + args.MASK_BETA * mask_loss_value

            bpp_loss.update(out_criterion["bpp_loss"])
            mse_loss.update(out_criterion["mse_loss"])
            psnr.update(out_criterion['psnr'])
            percloss.update(perc_loss)
            totalloss.update(total_loss)

        txt = f"Loss: {totalloss.avg:.3f} | MSE loss: {mse_loss.avg:.5f} | Perception loss: {percloss.avg:.4f} | Bpp loss: {bpp_loss.avg:.4f}"
        tqdm_meter.set_postfix_str(txt)

    model.train()
    print(f"Epoch: {epoch} | bpp loss: {bpp_loss.avg:.5f} | psnr: {psnr.avg:.5f}")
    return totalloss.avg



def test_epoch(test_dataloader, model, criterion_rd, predictor, evaluator):
    model.eval()
    device = next(model.parameters()).device
    pixel_mean = torch.Tensor([103.530, 116.280, 123.675]).view(-1, 1, 1).to(device)

    bpp_loss = AverageMeter()
    psnr = AverageMeter()

    with torch.no_grad():
        tqdm_meter = tqdm.tqdm(enumerate(test_dataloader),leave=False, total=len(test_dataloader))
        for i, batch in tqdm_meter:
            with ExitStack() as stack:
                ## model to eval()
                if isinstance(predictor.model, nn.Module):
                    stack.enter_context(inference_context(predictor.model))
                stack.enter_context(torch.no_grad())

                align = Alignment(divisor=256, mode='resize').to(device)
                rcnn_align = Alignment(divisor=32).to(device)

                img = read_image(batch[0]["file_name"], format="BGR")
                d = torch.stack([batch[0]['image'].float().div(255)]).flip(1).to(device)
                align_d = align.align(d)

                out_net = model(align_d)
                out_net['x_hat'] = align.resume(out_net['x_hat']).clamp_(0, 1)
                out_criterion = criterion_rd(out_net, d)

                trand_y_tilde = out_net['x_hat'].flip(1).mul(255)
                trand_y_tilde = rcnn_align.align(trand_y_tilde - pixel_mean)

                bpp_loss.update(out_criterion["bpp_loss"])
                psnr.update(out_criterion['psnr'])

                ## MaskRCNN
                predictions = predictor(img, trand_y_tilde)
                evaluator.process(batch, [predictions])
            txt = f"Bpp loss: {bpp_loss.avg:.4f} | PSNR loss: {psnr.avg:.4f}"
            tqdm_meter.set_postfix_str(txt)

    results = evaluator.evaluate()
    model.train()
    print(f"bpp loss: {bpp_loss.avg:.5f} | psnr: {psnr.avg:.5f}")
    return


def save_checkpoint(state, is_best, base_dir, filename="checkpoint.pth.tar"):
    logging.info(f"Saving checkpoint: {base_dir+filename}")
    torch.save(state, base_dir+filename)
    if is_best:
        logging.info(f"Saving BEST checkpoint: {base_dir+filename}")
        shutil.copyfile(base_dir+filename, base_dir+"checkpoint_best_loss.pth.tar")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Example training script.")
    parser.add_argument(
        "-c",
        "--config",
        default="config/vpt_default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        '--name', 
        default=datetime.now().strftime('%Y-%m-%d_%H_%M_%S'), 
        type=str,
        help='Result dir name', 
    )
    given_configs, remaining = parser.parse_known_args(argv)
    with open(given_configs.config) as file:
        yaml_data= yaml.safe_load(file)
        parser.set_defaults(**yaml_data)

    parser.add_argument("-T", "--TEST", action='store_true', help='Testing')
    
    args = parser.parse_args(remaining)
    
    return args


def main(argv):
    args = parse_args(argv)
    base_dir = init(args)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
    
    setup_logger(base_dir + '/' + time.strftime('%Y%m%d_%H%M%S') + '.log')
    msg = f'======================= {args.name} ======================='
    logging.info(msg)
    for k in args.__dict__:
        logging.info(k + ':' + str(args.__dict__[k]))
    logging.info('=' * len(msg))

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    if args.dataset=='coco':
        cfg = get_cfg() # get default cfg
        cfg.merge_from_file("./config/faster_rcnn_R_50_FPN_3x.yaml")
        cfg.MODEL.WEIGHTS = args.fastrcnn_path
    
        det_transformer = transforms.Compose([
            transforms.RandomCrop((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor()
        ])

        ## Training
        train_dataset = MSCOCO(args.dataset_path+"/train2017/",
                               det_transformer,
                               "./examples/utils/img_list.txt")
        val_dataset = Kodak(args.dataset_path+"/Kodak/", transforms.ToTensor())

        train_dataloader = DataLoader(train_dataset,
                                      batch_size=args.batch_size,
                                      num_workers=args.num_workers,
                                      shuffle=True,
                                      pin_memory=(device=="cuda"))
        val_dataloader = DataLoader(val_dataset,
                                    batch_size=args.test_batch_size,
                                    num_workers=args.num_workers,
                                    shuffle=False,
                                    pin_memory=(device=="cuda"))
        
        ## Testing
        if args.TEST:
            json_path = args.dataset_path + "/annotations/instances_val2017.json"
            image_path = args.dataset_path + "/val2017"
            register_coco_instances("compressed_coco", {}, json_path, image_path)
            evaluator = COCOEvaluator("compressed_coco", cfg, False, output_dir="./coco_log")
            evaluator.reset()

            test_dataloader = build_detection_test_loader(cfg, "compressed_coco")
        
            cfg.MODEL.META_ARCHITECTURE = 'GeneralizedRCNN_with_Rate'
            predictor = ModPredictor(cfg)

    # net = image_models[args.model](quality=int(args.quality_level), prompt_config=args)
    if args.TRANSFER_TYPE == "lora":
        lora_cfg = build_lora_config(args)
        net = image_models[args.model](quality=int(args.quality_level),
                                    prompt_config=args,
                                    lora_config=lora_cfg)
    else:
        net = image_models[args.model](quality=int(args.quality_level),
                                   prompt_config=args)
    net = net.to(device)

    if args.TRANSFER_TYPE == "lora":
        for p in net.parameters():
            p.requires_grad = False
        for k, p in net.named_parameters():
            if k.endswith("lora_A") or k.endswith("lora_B"):
                p.requires_grad = True
    elif args.TRANSFER_TYPE == "prompt":
        for k, p in net.named_parameters():
            if "prompt" not in k:
                p.requires_grad = False


    optimizer = configure_optimizers(net, args)
    lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[], gamma=0.1)
    rdcriterion = RateDistortionLoss(lmbda=args.lmbda)
    taskcriterion = TaskLoss(cfg, device)
    
    # Instantiate mask distillation loss if enabled
    maskcriterion = None
    if hasattr(args, 'MASK_BETA') and args.MASK_BETA > 0:
        use_dice = not hasattr(args, 'MASK_LOSS_TYPE') or args.MASK_LOSS_TYPE in ['dice', 'combined']
        use_bce = not hasattr(args, 'MASK_LOSS_TYPE') or args.MASK_LOSS_TYPE in ['bce', 'combined']
        maskcriterion = MaskDistillationLoss(use_dice=use_dice, use_bce=use_bce)

    last_epoch = 0
    if args.checkpoint: 
        logging.info("Loading "+str(args.checkpoint))
        checkpoint = torch.load(args.checkpoint, map_location=device)
        
        if list(checkpoint["state_dict"].keys())[0][:7]=='module.':
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in checkpoint["state_dict"].items():
                name = k[7:] 
                new_state_dict[name] = v
        else:
            new_state_dict = checkpoint['state_dict']
        net.load_state_dict(new_state_dict, strict=True if args.TEST else False)

    if args.cuda and torch.cuda.device_count() > 1:
        net = CustomDataParallel(net)

    if args.TEST:
        test_epoch(test_dataloader, net, rdcriterion, predictor, evaluator)
        return

    best_loss = validation_epoch(-1, val_dataloader, net, rdcriterion, taskcriterion, args.VPT_lmbda, args, maskcriterion)
    tqrange = tqdm.trange(last_epoch, args.epochs)
    for epoch in tqrange:
        train_one_epoch(train_dataloader, optimizer, net, rdcriterion, taskcriterion, maskcriterion, args.VPT_lmbda, args)
        loss = validation_epoch(epoch, val_dataloader, net, rdcriterion, taskcriterion, args.VPT_lmbda, args, maskcriterion)
        lr_scheduler.step()

        is_best = loss < best_loss
        best_loss = min(loss, best_loss)

        if args.save:
            save_checkpoint(
                {
                    "epoch": epoch,
                    "state_dict": net.state_dict(),
                    "loss": loss,
                    "optimizer": optimizer.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict(),
                },
                is_best,
                base_dir,
                filename='checkpoint.pth.tar'
            )
            if epoch%10==9:
                shutil.copyfile(base_dir+'checkpoint.pth.tar', base_dir+ f"checkpoint_{epoch}.pth.tar" )

    

if __name__ == "__main__":
    main(sys.argv[1:])
