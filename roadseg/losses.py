"""Training losses (fp32). Ignore pixels (label 0) give zero loss and zero gradient.

Lovász hinge: Berman et al., CVPR 2018. Soft clDice: Shit et al., CVPR 2021 (soft skeleton
by iterated min/max pooling; iters set from measured road widths, see configs/refiner_v1.json).
"""
import math

import torch
from torch.nn import functional as F


def targets(labels):
    labels = labels.long()
    return (labels == 3).float()[:, None], (labels != 0)[:, None]


def masked_bce(logits, gt, valid, weight=None, smoothing=0.0):
    """Mean BCE over valid pixels. `weight` (optional float map, broadcastable to logits) scales each pixel's
    loss; the divisor stays the number of valid pixels, so a weight w multiplies the loss by w (it is not a
    weighted mean). `smoothing` eps (default 0 = the plain targets) trains against gt * (1 - eps) + eps / 2,
    i.e. targets eps/2 and 1 - eps/2."""
    if smoothing:
        gt = gt * (1.0 - smoothing) + smoothing / 2.0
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


def soft_cldice(logits, gt, valid, iters, scale=2, per_image=False):
    """Computed on maps average-pooled by `scale` (memory: each iteration saves ~0.05 GiB per
    1024² image at full resolution). `iters` counts pooled pixels.

    per_image False (default): the skeleton sums are pooled over the whole batch, one clDice. True: the sums
    run over dims 1..3 of each image and the B clDice values are averaged, so an image without road keeps its
    own gradient (tprec = 1 / (sum sp + 1)) whatever else is in the batch."""
    v = valid.float()
    p = torch.sigmoid(logits.float()) * v
    g = gt * v
    if scale > 1:
        p, g = F.avg_pool2d(p, scale), F.avg_pool2d(g, scale)
    sp, sg = _soft_skel(p, iters), _soft_skel(g, iters)
    total = (lambda x: x.sum((1, 2, 3))) if per_image else (lambda x: x.sum())  # noqa: E731
    tprec = (total(sp * g) + 1) / (total(sp) + 1)
    tsens = (total(sg * p) + 1) / (total(sg) + 1)
    loss = 1 - 2 * tprec * tsens / (tprec + tsens)
    return loss.mean() if per_image else loss


def step_loss(logits, gt, valid, iters, w=(1.0, 1.0, 0.5), cldice_per_image=False, label_smoothing=0.0):
    """w = (BCE, Lovasz, clDice) weights. A Lovasz weight of 0 skips the hinge (its sort is the costly part);
    label_smoothing applies to the BCE term only."""
    bce = w[0] * masked_bce(logits, gt, valid, smoothing=label_smoothing)
    lovasz = w[1] * lovasz_hinge(logits, gt, valid) if w[1] else 0.0
    return bce + lovasz + w[2] * soft_cldice(logits, gt, valid, iters, per_image=cldice_per_image)


def ceiling_loss(logits, valid, c):
    """Mean over valid pixels of relu(|logit| - c)^2: zero for logits in [-c, c], so it only pulls back
    logits that saturate beyond the ceiling."""
    v = valid.float()
    return ((F.relu(logits.float().abs() - c) ** 2) * v).sum() / v.sum().clamp(min=1)


def distill_loss(student, teacher, valid, tau=1.0):
    """Mean over valid pixels of the per-pixel KL(Bern(sigmoid(teacher / tau)) || Bern(sigmoid(student /
    tau))): the BCE of sigmoid(student / tau) against the soft target sigmoid(teacher / tau) minus the
    target's own entropy, so the gradient into the student is the BCE's and the loss is 0 where student ==
    teacher. The teacher is detached (no gradient flows into it)."""
    t_logit = teacher.detach().float() / tau
    t = torch.sigmoid(t_logit)
    kl = (F.binary_cross_entropy_with_logits(student.float() / tau, t, reduction="none")
          - F.binary_cross_entropy_with_logits(t_logit, t, reduction="none"))
    v = valid.float()
    return (kl * v).sum() / v.sum().clamp(min=1)


def _empty_images(gt, valid):
    """Bool [B]: the image has at least one valid pixel and no valid GT road pixel."""
    return ((gt * valid).flatten(1).sum(1) == 0) & valid.flatten(1).any(1)


def neg_topk_loss(logits, gt, valid, frac=0.001):
    """Hard-negative BCE on images without road: for each image whose valid GT has no road pixel, the mean
    softplus (BCE to 0) of its top ceil(frac * n_valid) valid logits; summed over those images and divided
    by the batch size B (so an empty image's gradient does not depend on what else is in the batch, and
    grad_accum micro-batches add up to the full-batch value). Images with road get zero loss and gradient."""
    lg = logits.float()
    out = lg.sum() * 0
    for b in torch.nonzero(_empty_images(gt, valid)).flatten().tolist():
        x = lg[b][valid[b]]
        k = max(1, math.ceil(frac * x.numel()))
        out = out + F.softplus(torch.topk(x, k).values).mean()
    return out / lg.shape[0]


def interior_hole_loss(logits, gt, valid, r=2):
    """False-negative penalty on the interior of true road (pinhole lattice, wave 6): the BCE road term
    softplus(-logit) at every valid pixel whose whole (2r+1) x (2r+1) neighbourhood is GT road (GT road
    eroded by r px; a max-pool of 1 - gt, so ignore pixels and background both erode, the image border does
    not), summed and divided by the number of valid pixels. That divisor makes lam = 1 the same per-pixel
    weight as masked_bce (a tile or batch with little road does not get a larger per-pixel gradient, as a
    divisor of the interior count would give). Zero value and zero gradient outside the interior, so road
    edges (and so BIoU / boundary placement) are not pushed; zero on an image without road."""
    gt = gt.float()
    interior = (1.0 - F.max_pool2d(1.0 - gt, 2 * r + 1, stride=1, padding=r)) * valid.float()
    fn = F.softplus(-logits.float())
    return (interior * fn).sum() / valid.float().sum().clamp(min=1)


def tversky_loss(logits, gt, valid, alpha, beta):
    """Soft Tversky loss (Salehi et al. 2017, arXiv 1706.05721): 1 - TP / (TP + alpha * FP + beta * FN) on
    sigmoid probabilities over valid pixels, pooled over the batch. TP = sum p * gt, FP = sum p * (1 - gt),
    FN = sum (1 - p) * gt. beta > alpha makes a missed road pixel cost more than a false one (recall-leaning);
    alpha = beta = 0.5 is soft Dice. A batch with no road and p = 0 has denominator 0: the loss is then 1."""
    p, g, v = torch.sigmoid(logits.float()), gt.float(), valid.float()
    tp = (p * g * v).sum()
    fp = (p * (1 - g) * v).sum()
    fn = ((1 - p) * g * v).sum()
    return 1 - tp / (tp + alpha * fp + beta * fn).clamp(min=1e-6)


def stay_put_loss(y, y0, gt, valid, floor=-4.0):
    """Stay-put anchor on images without road: per such image the mean over valid pixels of
    relu(y - max(y0, floor)) (y may not rise above its first guess, nor above `floor` where y0 is lower);
    summed over those images and divided by the batch size B. y0 is detached. Zero where y <= max(y0, floor)
    and on images with road."""
    empty = _empty_images(gt, valid).view(-1, 1, 1, 1)
    v = (valid & empty).float()
    rise = F.relu(y.float() - torch.clamp(y0.detach().float(), min=floor))
    return ((rise * v).flatten(1).sum(1) / v.flatten(1).sum(1).clamp(min=1)).sum() / y.shape[0]


def settle_loss(y, y_in, valid):
    """Change of the answer one step makes, in probability: mean over valid pixels of
    (sigmoid(y) - sigmoid(y_in))^2, y_in detached. Zero iff the step leaves every valid pixel's probability
    unchanged; at most 1 per pixel. A move from a confident answer towards the other side costs nearly its
    full square (logit 4 -> -4: 0.93), more confidence on the same side nearly nothing (4 -> 8: 3e-4)."""
    v = valid.float()
    d = torch.sigmoid(y.float()) - torch.sigmoid(y_in.detach().float())
    return (d * d * v).sum() / v.sum().clamp(min=1)
