"""
CARN-X  --  What the app needs to know about the model without loading it
=========================================================================
The features the sequence encoder reads, and where the trained model is kept.
Importing this does not import torch, so a screen that shows no forecast does
not wait for it.
"""

from __future__ import annotations

import os

DEFAULT_SEQ_FEATURES: tuple[str, ...] = (
    "mstr_ret_1",
    "mstr_rv_20",
    "mstr_ewmavol",
    "mstr_dd_60",
    "mstr_pricez_20",
    "btc_ret_1",
    "btc_rv_20",
    "ibit_ret_1",
    "mstr_btc_resid_20",
    "mstr_btc_beta_60",
    "vix_level",
    "tnx_chg_5",
)

_BUILTIN_MODEL_PATH = "./carnx_checkpoints/production_model.pt"


def default_model_path() -> str:
    """Resolved live each call so ``CARNX_MODEL_PATH`` (set by tests / experiments
    to avoid clobbering the real model) always takes effect."""
    return os.environ.get("CARNX_MODEL_PATH") or _BUILTIN_MODEL_PATH
