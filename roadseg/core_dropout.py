"""Training-only residual dropout in the shared refiner core (arm `cdrop`, tblst800). Never shipped as code.

`attach(model, p)` registers a forward hook on every residual sub-layer output of every block of
`model.core`: the local mixer's output layer (`local.out`, when the block has one), the attention output
projection (`proj`, plus `projc` in an axial block) and the MLP (`mlp`). Each hook returns
`F.dropout(out, p, training=module.training)`: inverted dropout on the branch before it is added to the
residual stream ("residual dropout", Vaswani et al. 2017, section 5.4).

Why hooks and not a model option: dropout has no parameters, so the state dict, and with it every
checkpoint, is the plain model's. The checkpoint loads into the unchanged evaluation path
(scripts/run_eval.py --variant v2, the staff runner), which never attaches the hooks; and in eval mode a hook
returns its input unchanged, so even a hooked model evaluates bit for bit like the plain one. No dropout at
inference, prefix consistency untouched (CLAUDE.md hard rules).

Masks: every core call draws fresh masks, so the K steps of one unroll see independent masks (not the
shared-mask "variational" dropout of Gal & Ghahramani 2016). The draws come from the default CUDA generator;
train.fit's data order and K draws come from its CPU generators gen / sig_gen, so a run stays seed-paired with
its control. Attention-probability dropout is not covered: the softmax lives in the plain function `_attend`
(cli/submission/refiner.py), which no module hook reaches.

Config key (read by scripts/train_refiner_dropout.py; roadseg/train.py ignores it, run.json records it):
"core_dropout": {"p": number in [0, 1)}. Absent or p = 0 attaches nothing.
"""
from torch.nn import functional as F

KEY = "core_dropout"
SITES = ("local.out", "proj", "projc", "mlp")  # residual sub-layer outputs of a Block / V2Block


def parse(config):
    """config -> p (0.0 when the key is absent). ValueError for anything but {"p": number in [0, 1)}."""
    spec = config.get(KEY)
    if spec is None:
        return 0.0
    if not isinstance(spec, dict) or set(spec) != {"p"}:
        raise ValueError(f"config {KEY} must be {{'p': number in [0, 1)}}, got {spec!r}")
    p = spec["p"]
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p < 1:
        raise ValueError(f"config {KEY}.p must be a number in [0, 1), got {p!r}")
    return float(p)


def _get(module, path):
    for part in path.split("."):
        module = getattr(module, part, None)
        if module is None:
            return None
    return module


def site_modules(model):
    """[(name, module)] of every residual sub-layer output of model.core's blocks, block by block."""
    blocks = getattr(model.core, "blocks", None)
    if blocks is None:
        raise ValueError(f"{type(model.core).__name__} has no `blocks`: core_dropout needs one shared Core "
                         "(the untied variant is not supported)")
    return [(f"core.blocks.{i}.{site}", m) for i, blk in enumerate(blocks) for site in SITES
            if (m := _get(blk, site)) is not None]


def attach(model, p):
    """Hook dropout onto every site of `model` (none when p == 0); returns the hook handles. The state dict
    is unchanged."""
    if isinstance(p, bool) or not 0 <= p < 1:
        raise ValueError(f"dropout p must be in [0, 1), got {p!r}")
    if p == 0:
        return []

    def hook(module, args, out):
        return F.dropout(out, p, module.training)
    return [m.register_forward_hook(hook) for _, m in site_modules(model)]


def wrap(build, config):
    """A zero-argument builder for train.fit: `build` itself when the config's p is 0 (the plain path,
    unchanged), else build() with the hooks attached."""
    p = parse(config)
    if p == 0:
        return build

    def build_with_dropout():
        model = build()
        n = len(attach(model, p))
        print(f"CORE_DROPOUT p={p} hooks={n}", flush=True)
        return model
    return build_with_dropout
