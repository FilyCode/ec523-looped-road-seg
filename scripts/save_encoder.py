#!/usr/bin/env python3
"""Save the pretrained encoder E once to ENCODER_FILE of the module roadseg.encoder_select selects (skips if
present; ROADSEG_ENCODER_MODULE redirects it, e.g. side_v3l_2048 shares side_v3l's existing file)."""
import _bootstrap  # noqa: F401
from safetensors.torch import save_file

from roadseg.encoder_select import active_encoder as ae
from roadseg.encoders import dinov2

if ae.ENCODER_FILE.exists():
    print("ENCODER_EXISTS", ae.ENCODER_FILE)
else:
    ae.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    vit = dinov2.build_vit(ae.VIT_NAME, ae.IMG_SIZE, pretrained=True)
    save_file({k: v.contiguous() for k, v in vit.state_dict().items()}, str(ae.ENCODER_FILE),
              metadata={"vit_name": ae.VIT_NAME, "img_size": str(ae.IMG_SIZE)})
    print("ENCODER_SAVED", ae.ENCODER_FILE)
