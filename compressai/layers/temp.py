class LoRALinear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        y = F.linear(x, self.weight, self.bias)
        if self.lora_rank > 0:
            z = self.lora_dropout(x)
            z = F.linear(z, self.lora_A)
            z = F.linear(z, self.lora_B)
            y = y + z * self.lora_scaling
        return y

class WindowAttention(nn.Module):
    def __init__(self, ...):
        # Existing code ...
        
        # self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.qkv = LoRALinear(dim, dim * 3, bias=qkv_bias, 
                              lora_config=lora_config, 
                              target="attn_qkv")
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = LoRALinear(dim, dim, bias=True, 
                               lora_config=lora_config, 
                               target="attn_proj")
        
class TaskLoss(nn.Module):
    # Existing code ...
    
    def _build_mask(self, feat_dict, spatial_hw, detach=False):
        H, W = spatial_hw
        masks = []
        for key in self.mask_keys:
            feat = feat_dict[key]
            mag = feat.abs().mean(dim=1, keepdim=True)
            mag = F.interpolate(mag, size=(H, W), mode="bilinear", 
                                align_corners=False)
            masks.append(mag)
        mask = torch.stack(masks).sum(0)
        mask = mask - mask.amin(dim=(2, 3), keepdim=True)
        mask = mask / (mask.amax(dim=(2, 3), keepdim=True) + 1e-6)
        mask = mask.clamp(0.0, 1.0)
        if detach:
            mask = mask.detach()
        return mask

    def forward(self, output, d, train_mode=False, return_masks=False):
        # Existing code ...

        result = {"feat_loss": feat_loss}
        if return_masks:
            spatial_hw = (output["x_hat"].shape[2], output["x_hat"].shape[3])
            result["teacher_mask"] = self._build_mask(gt_out, 
                                                      spatial_hw, 
                                                      detach=True)
            result["student_mask"] = self._build_mask(task_net_out, 
                                                      spatial_hw, 
                                                      detach=False)
        return result


class MaskDistillationLoss(nn.Module):    
    def dice_loss(self, pred, target):
        smooth = 1.0
        pred_flat = pred.reshape(-1)
        target_flat = target.reshape(-1)
        intersection = (pred_flat * target_flat).sum()
        return 1 - (2. * intersection + smooth) / \
            (pred_flat.sum() + target_flat.sum() + smooth)
    
    def forward(self, pred_mask, target_mask):
        pred_mask = pred_mask.clamp(0.0, 1.0)
        target_mask = target_mask.clamp(0.0, 1.0)
        loss = 0.
        if self.use_dice:
            loss += self.dice_loss(pred_mask, target_mask)
        if self.use_bce:
            loss += self.bce(pred_mask, target_mask.detach())
        return loss

def main(args): 
    # Existing code ...
    
    rdcriterion = RateDistortionLoss(lmbda=args.lmbda)
    taskcriterion = TaskLoss(cfg, device)
    
    # Instantiate mask distillation loss if enabled
    maskcriterion = None
    if hasattr(args, 'MASK_BETA') and args.MASK_BETA > 0:
        use_dice = not hasattr(args, 'MASK_LOSS_TYPE') or args.MASK_LOSS_TYPE in ['dice', 'combined']
        use_bce = not hasattr(args, 'MASK_LOSS_TYPE') or args.MASK_LOSS_TYPE in ['bce', 'combined']
        maskcriterion = MaskDistillationLoss(use_dice=use_dice, use_bce=use_bce)