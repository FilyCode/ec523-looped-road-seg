"""Hypothesis E1 arm: the answer tokeniser is 16x16 average pooling. A control, NEVER submitted.

`AvgPoolRefiner` is `LoopRefiner` except for the line that tokenises the previous answer y: instead of
PixelUnshuffle(16) -> Linear(256, d) it average-pools tanh(y/4) over 16x16 cells -> Linear(1, d), so it
cannot see the layout of y inside a token. The decode (readout, PixelShuffle) is unchanged.

It lives outside cli/submission/. The staff run.json source hash does not cover this file, so
scripts/run_eval.py records `variant_code_sha256` (sha256 of this file) in report.json.
"""
import torch
from submission.refiner import LoopRefiner
from torch import nn
from torch.nn import functional as F


class AvgPoolRefiner(LoopRefiner):
    def __init__(self, feature_channels, d=192, depth=3, heads=6, window=8, n_global=4, stride=16):
        super().__init__(feature_channels, d, depth, heads, window, n_global, stride)
        self.ytok = nn.Linear(1, d)  # replaces Linear(stride*stride, d)

    def step(self, features, state, previous_logits):
        self._check(features, previous_logits)
        h, w = features.shape[-2:]
        n = h * w
        if state.shape[1] != n + self.global_tokens.shape[0]:
            raise ValueError("State does not match the feature grid")
        pooled = F.avg_pool2d(torch.tanh(previous_logits / 4), self.stride)  # [B,1,h,w]
        yt = self.ytok(pooled.flatten(2).transpose(1, 2))  # [B,n,1] -> [B,n,d]
        x = state + F.pad(self._context(features) + yt, (0, 0, 0, self.global_tokens.shape[0]))
        z = self.core(x, n, (h, w))
        delta = self.shuffle(self.readout(z[:, :n]).transpose(1, 2).reshape(z.shape[0], -1, h, w))
        y = previous_logits + 4 * torch.tanh(delta / 4)
        return z, y
