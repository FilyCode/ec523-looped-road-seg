"""Encoder-module indirection for side-track A/B work (T8). Unset ROADSEG_ENCODER_MODULE and every
caller gets the exact same `roadseg.active_encoder` object every other job depends on -- identity-equal
via sys.modules, not just value-equal. Set it to redirect a side-track job (e.g. to
`roadseg.encoders.side_v3l`) without editing `active_encoder.py` or any of its default consumers.
"""
import importlib
import os

active_encoder = importlib.import_module(os.environ.get("ROADSEG_ENCODER_MODULE", "roadseg.active_encoder"))
