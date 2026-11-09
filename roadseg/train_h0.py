"""Train H0 on cached frozen-E features (recipe from the encoder probe, job 8059822)."""
import time

import numpy as np
import torch
from metrics import Counts, image_counts, summarize  # staff, unchanged

from roadseg import signals
from roadseg.encoders.dinov2 import H0Head, h0_logits
from roadseg.losses import masked_bce, step_loss, targets

# Local copy of roadseg/train.py's GRID_GROUPS: avoids importing the whole refiner training module (unrolled
# cores, EMA, aux heads) into the much lighter H0 trainer just for this one dict.
GRID_GROUPS = {"flip": signals.FLIPS, "d4": signals.DIHEDRAL}


def fit(feats, labels, seed, epochs=40, bs=8, device="cuda", loss="bce", iters=8, tag="h0", rows=None,
       head=None, grid_flip=None, weights=None):
    """`rows`: indices of the training tiles in feats / labels (None = all). Same draws and result as fitting
    on feats[rows], without that copy in RAM.

    W2 (`scripts/train_h0_w2.py`) knobs, each `None` by default so the production call (`scripts/train_h0.py`)
    is bit-for-bit unchanged: `head` trains the given module instead of a fresh `H0Head` (e.g. `H0HeadBig`);
    `grid_flip` ({"p": .., "group": "flip"|"d4"}) applies `signals.dihedral` to the batch's features and
    labels together, same element, same spirit as the refiner's `roadseg/train.py:forward_backward` (this is
    the experiment that tests the "No grid flips" claim below, not an assumption of it); `weights` (a 1D
    tensor over the same index space as `rows`/`feats`) draws batches by `torch.multinomial` instead of a
    uniform permutation, for oversampling (KL-018)."""
    torch.manual_seed(seed)
    t0 = time.time()
    done = 0
    head = head.to(device) if head is not None else H0Head(feats.shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    n = feats.shape[0] if rows is None else len(rows)
    steps = epochs * max(1, n // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    fg = torch.Generator().manual_seed(seed + 1_000_000) if grid_flip is not None else None
    for _ in range(epochs):
        draw = (torch.multinomial(weights, n, replacement=True, generator=g) if weights is not None
               else torch.randperm(n, generator=g))
        for i in range(max(1, n // bs)):
            idx = draw[i * bs:(i + 1) * bs]
            if rows is not None:
                idx = rows[idx]
            f = feats[idx].to(device).float()
            gt, valid = targets(labels[idx].to(device))
            if grid_flip is not None and float(torch.rand(1, generator=fg)) < float(grid_flip.get("p", 0.5)):
                ids = GRID_GROUPS[grid_flip.get("group", "flip")]
                t = int(torch.randint(1, len(ids), (1,), generator=fg))
                f, gt, valid = signals.dihedral(f, t), signals.dihedral(gt, t), signals.dihedral(valid, t)
            logits = h0_logits(head, f, gt.shape[-2:])
            # "No grid flips" (default): flipping the cached token grid does not flip what is inside each
            # patch. grid_flip tests that claim empirically (W2) rather than assuming it.
            value = masked_bce(logits, gt, valid) if loss == "bce" else step_loss(logits, gt, valid, iters)
            opt.zero_grad()
            value.backward()
            opt.step()
            sched.step()
            done += 1
            if done % 100 == 0:
                print(f"H0_PROGRESS tag={tag} step={done}/{steps} loss={value.item():.4f} "
                      f"sec={time.time() - t0:.0f}", flush=True)
    return head.eval()


@torch.no_grad()
def score(head, feats, labels, domains, rows=None):
    """Staff quality of `head` on the tiles `rows` of feats / labels / domains (None = all)."""
    device = next(head.parameters()).device
    total, by = Counts(), {}
    for i in range(feats.shape[0]) if rows is None else rows.tolist():
        y = h0_logits(head, feats[i:i + 1].to(device).float(), labels.shape[-2:])
        p = torch.sigmoid(y)[0, 0].cpu().numpy().astype(np.float32)
        c = image_counts(p, labels[i].numpy())
        total = total + c
        by[domains[i]] = by.get(domains[i], Counts()) + c
    out = {"overall": summarize(total), **{d: summarize(c) for d, c in by.items()}}
    for v in out.values():
        v.pop("counts")
    return out


@torch.no_grad()
def calibration(head, feats, labels, bins=10):
    device = next(head.parameters()).device
    conf, hit, n, abs_logit = torch.zeros(bins), torch.zeros(bins), torch.zeros(bins), 0.0
    total = 0
    for i in range(feats.shape[0]):
        y = h0_logits(head, feats[i:i + 1].to(device).float(), labels.shape[-2:])[0, 0].cpu()
        gt, valid = targets(labels[i:i + 1])
        y, gt = y[valid[0, 0]], gt[0, 0][valid[0, 0]]
        p = torch.sigmoid(y)
        b = (p * bins).long().clamp(max=bins - 1)
        conf += torch.bincount(b, p, bins)
        hit += torch.bincount(b, gt, bins)
        n += torch.bincount(b, minlength=bins).float()
        abs_logit += y.abs().sum().item()
        total += y.numel()
    ece = ((conf - hit).abs().sum() / n.sum()).item()
    return {"mean_abs_logit": abs_logit / max(total, 1), "ece": ece}
