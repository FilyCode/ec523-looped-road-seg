"""Training losses (fp32). Ignore pixels (label 0) give zero loss and zero gradient.

Lovász hinge: Berman et al., CVPR 2018. Soft clDice: Shit et al., CVPR 2021 (soft skeleton
by iterated min/max pooling; iters set from measured road widths, see configs/refiner_v1.json).
"""
import torch
from torch.nn import functional as F


def targets(labels):
    labels = labels.long()
    return (labels == 3).float()[:, None], (labels != 0)[:, None]


def masked_bce(logits, gt, valid, weight=None):
    """Mean BCE over valid pixels. `weight` (optional float map, broadcastable to logits) scales each pixel's
    loss; the divisor stays the number of valid pixels, so a weight w multiplies the loss by w (it is not a
    weighted mean)."""
    loss = F.binary_cross_entropy_with_logits(logits.float(), gt, reduction="none")
    v = valid.float()
    w = v if weight is None else v * weight
    return (loss * w).sum() / v.sum().clamp(min=1)


def _lovasz_grad(gt_sorted):
    gts = gt_sorted.sum()
    inter = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jac = 1.0 - inter / union
    jac[1:] = jac[1:] - jac[:-1]
    return jac


def lovasz_hinge(logits, gt, valid):
    out = []
    for lg, g, v in zip(logits.float(), gt, valid, strict=True):
        lg, g = lg[v], g[v]
        if lg.numel() == 0:
            continue
        signs = 2 * g - 1
        errors = 1 - lg * signs
        errors_sorted, perm = torch.sort(errors, descending=True)
        out.append(torch.dot(F.relu(errors_sorted), _lovasz_grad(g[perm])))
    return torch.stack(out).mean() if out else logits.sum() * 0


def _soft_erode(x):
    return -F.max_pool2d(-x, 3, 1, 1)


def _soft_dilate(x):
    return F.max_pool2d(x, 3, 1, 1)


def _soft_skel(x, iters):
    skel = F.relu(x - _soft_dilate(_soft_erode(x)))
    for _ in range(iters):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_dilate(_soft_erode(x)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice(logits, gt, valid, iters, scale=2):
    """Computed on maps average-pooled by `scale` (memory: each iteration saves ~0.05 GiB per
    1024² image at full resolution). `iters` counts pooled pixels."""
    v = valid.float()
    p = torch.sigmoid(logits.float()) * v
    g = gt * v
    if scale > 1:
        p, g = F.avg_pool2d(p, scale), F.avg_pool2d(g, scale)
    sp, sg = _soft_skel(p, iters), _soft_skel(g, iters)
    tprec = ((sp * g).sum() + 1) / (sp.sum() + 1)
    tsens = ((sg * p).sum() + 1) / (sg.sum() + 1)
    return 1 - 2 * tprec * tsens / (tprec + tsens)


def step_loss(logits, gt, valid, iters, w=(1.0, 1.0, 0.5)):
    return (w[0] * masked_bce(logits, gt, valid) + w[1] * lovasz_hinge(logits, gt, valid)
            + w[2] * soft_cldice(logits, gt, valid, iters))
