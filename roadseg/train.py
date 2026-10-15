"""Refiner training on cached features. H0 frozen. One EMA checkpoint serves every K."""
import json
import math
import random
from pathlib import Path

import torch
from safetensors.torch import save_file

from roadseg import cache, data
from roadseg.encoders.dinov2 import h0_logits
from roadseg.losses import step_loss, targets


class TileSet(torch.utils.data.Dataset):
    def __init__(self, tiles, key, feature_root, stress_root=None, stress_fraction=0.0, seed=0):
        self.tiles, self.key, self.root = tiles, key, Path(feature_root)
        self.stress_root, self.stress_fraction, self.seed = stress_root, stress_fraction, seed
        self.epoch = 0

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, i):
        t = self.tiles[i]
        rng = random.Random(f"{self.seed}:{self.epoch}:{i}")
        if self.stress_root is not None and rng.random() < self.stress_fraction:
            img = Path(self.stress_root) / "images" / f"{data.tile_id(t)}.png"
            f = cache.read(cache.path_for(self.root, self.key, t, "stress1001"), self.key, data.sha256(img))
        else:
            f = cache.read(cache.path_for(self.root, self.key, t), self.key, t.image_sha256)
        return f, torch.from_numpy(data.load_tile(t)[1]), data.fold_of(t)


def pick_weights(gen, config):
    if float(torch.rand(1, generator=gen)) < config["p_k6"]:
        return list(config["step_weights_k6"])
    return list(config["step_weights"])


@torch.no_grad()
def oof_y0(fold_heads, f, fold, out_hw):
    y_from = [h0_logits(h, f, out_hw) for h in fold_heads]  # y_from[k]: head trained on fold k
    pick_other = (fold == 0).view(-1, 1, 1, 1).to(f.device)
    return torch.where(pick_other, y_from[1], y_from[0])


def unroll_loss(model, f, y0, gt, valid, weights, iters, loss_w):
    state, y, total = model.initialize(f, y0), y0, 0.0
    for w in weights:
        state, y = model.step(f, state, y)
        if w:
            total = total + w * step_loss(y, gt, valid, iters, loss_w)
    return total


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self):
        return self.shadow


def fit(config, train_set, fold_heads, device, run_dir, build, max_steps=None):
    torch.manual_seed(config["seed"])
    gen = torch.Generator().manual_seed(config["seed"])
    model = build().to(device).train()
    ema = EMA(model, config["ema_decay"])
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    loader = torch.utils.data.DataLoader(train_set, batch_size=config["batch_size"], shuffle=True,
                                         num_workers=4, drop_last=True, generator=gen)
    total_steps = max_steps or config["epochs"] * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / config["warmup_steps"])
                                              * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    log, step = [], 0
    while step < total_steps:
        for f, lab, fold in loader:
            f, lab = f.to(device).float(), lab.to(device)
            y0 = oof_y0(fold_heads, f, fold, lab.shape[-2:])
            gt, valid = targets(lab)
            weights = pick_weights(gen, config)
            loss = unroll_loss(model, f, y0, gt, valid, weights, config["cldice_iters"],
                               config["loss_weights"])
            k = len(weights)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            opt.step()
            sched.step()
            ema.update(model)
            if step % 50 == 0:
                log.append({"step": step, "k": k, "loss": loss.item()})
            step += 1
            if step >= total_steps:
                break
        train_set.epoch += 1
    run_dir = Path(run_dir)
    for name, sd in (("refiner_ema", ema.state_dict()), ("last", model.state_dict())):
        save_file({k: v.contiguous().cpu() for k, v in sd.items()}, str(run_dir / f"{name}.safetensors"))
    (run_dir / "loss_log.json").write_text(json.dumps(log) + "\n")
    return ema
