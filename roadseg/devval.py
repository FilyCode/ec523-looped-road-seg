"""Per-epoch validation inside a training job (config val_every; T9 epoch-count curve, owner 2026-11-06).

DevValidator scores an EMA state dict on a fixed tile set: the loss of the K=4 output (the same step_loss as
training, config loss_weights / cldice_iters) and the staff quality A at K=4, overall and per domain
(cli/metrics.py image_counts + summarize, counts pooled as cli/evaluate.py pools them), from the cached clean
features of those tiles with a frozen head's logits as y0. scripts/train_refiner.py dev_validator picks the
tiles and the head to match the run's evaluation:
- two-fold schemes: every dev tile (owner 2026-11-06: all 1112, not a subset), y0 from the baseline file's H0
  (on the same encoder features the evaluation's baseline adapter computes);
- CV round k (fold_scheme cv5_v1, owner 2026-11-07): every labelled tile of fold k, train, dev and holdout
  (the eval_cv manifest; none is a training tile of the round), y0 from head x{k} (the head of the round's
  eval_cv baseline). Round "final" has no held-out tile and is refused.

Differences from scripts/run_eval.py: probabilities stay float32 in memory (no .npy round trip), and only
K=4 on clean tiles is scored (no stress), so A_K4 here is not the leaderboard score.

The checkpoint chosen by this A is selected on the validated tiles, so its score there is optimistic. The
final all-data model has no validation set: the purpose is to choose an epoch count (CV: the epoch where the
mean over folds peaks), never to ship the best-on-validation checkpoint.
The validator draws no random numbers and loads no DataLoader, so training's RNG streams are untouched.
"""
import numpy as np
import torch
from submission.v2 import with_rgb

from roadseg import cache, data
from roadseg.encoders.dinov2 import h0_logits
from roadseg.losses import step_loss, targets
from roadseg.train import needs_rgb

STEPS = 4  # the K of the score's dominant component (weight 0.4)
DOMAINS = ("urban", "rural")


def _staff_metrics():
    from metrics import image_counts, summarize  # staff module (cli/ on sys.path)
    return image_counts, summarize


class DevValidator:
    def __init__(self, config, build, tiles, key, feature_root, head, device, batch_size=4,
                 splits=frozenset({"dev"})):
        """`splits`: the splits the tiles may come from (CV rounds: all three); ValueError otherwise."""
        if not tiles or not {t.split for t in tiles} <= set(splits):
            raise ValueError(f"DevValidator needs a non-empty list of tiles from splits {sorted(splits)}, "
                             f"got splits {sorted({t.split for t in tiles})}")
        self.config, self.tiles, self.key, self.root = config, tiles, key, feature_root
        self.head, self.device, self.bs = head, device, batch_size
        self.model = build().to(device).eval()
        self.rgb = needs_rgb(config)
        self.image_counts, self.summarize = _staff_metrics()

    def _batch(self, tiles):
        f = torch.stack([cache.read(cache.path_for(self.root, self.key, t), self.key, t.image_sha256)
                         for t in tiles])
        loaded = [data.load_tile(t) for t in tiles]
        lab = torch.from_numpy(np.stack([lb for _, lb in loaded]))
        rgb = torch.from_numpy(np.stack([r for r, _ in loaded])) if self.rgb else None
        return f.to(self.device).float(), lab.to(self.device), rgb

    @torch.no_grad()
    def __call__(self, state_dict):
        """{"val_loss", "a_k4", "a_k4_urban", "a_k4_rural"} of the EMA `state_dict` on the tiles."""
        self.model.load_state_dict(state_dict)
        total, loss_sum, counts, overall = 0, 0.0, {}, None
        for i in range(0, len(self.tiles), self.bs):
            f, lab, rgb = self._batch(self.tiles[i:i + self.bs])
            y0 = h0_logits(self.head, f, lab.shape[-2:])
            if rgb is not None:
                f = with_rgb(f, rgb.to(self.device).float())
            gt, valid = targets(lab)
            state, y = self.model.initialize(f, y0), y0
            for _ in range(STEPS):
                state, y = self.model.step(f, state, y0 if self.config.get("feedback") == "initial" else y)
            loss_sum += float(step_loss(y, gt, valid, self.config["cldice_iters"],
                                        self.config["loss_weights"])) * len(lab)
            total += len(lab)
            prob = torch.sigmoid(y.float()).squeeze(1).cpu().numpy()
            for t, p, lb in zip(self.tiles[i:i + self.bs], prob, lab.cpu().numpy(), strict=True):
                c = self.image_counts(p, lb)
                counts[t.domain] = counts[t.domain] + c if t.domain in counts else c
                overall = c if overall is None else overall + c
        out = {"val_loss": loss_sum / total, "a_k4": self.summarize(overall)["quality"]}
        for d in DOMAINS:
            out[f"a_k4_{d}"] = self.summarize(counts[d])["quality"] if d in counts else None
        return out
