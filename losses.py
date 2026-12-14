import torch
from torch import nn
from torch.nn import functional as F


class SegmentationCriterion(nn.Module):

    def forward(self, logits, target):
        target = target.long()
        valid = target != 255
        logits = logits.float()
        ce_pixels = F.cross_entropy(logits, target, ignore_index=255, reduction='none')
        ce = ce_pixels[valid].mean() if valid.any() else logits.sum() * 0.0
        clean_target = target.masked_fill(~valid, 0)
        prob = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(clean_target, 5).permute(0, 3, 1, 2).to(prob.dtype)
        active = valid.unsqueeze(1)
        prob = prob * active
        one_hot = one_hot * active
        intersection = (prob * one_hot).sum(dim=(0, 2, 3))
        total = (prob + one_hot).sum(dim=(0, 2, 3))
        dice = (1.0 - (2 * intersection + 1e-05) / (total + 1e-05)).mean()
        return (0.5 * ce + 0.5 * dice, ce, dice)
