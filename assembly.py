"""
CARN-X  --  Features and targets on one index
=============================================
The step between the market data and the model: the causal feature matrix
(features.py) and the multi-horizon targets (targets.py), on a shared index.
``dataset.py`` turns the result into tensors. Kept apart from it so that the
screens that only show data do not have to load torch.
"""

# ruff: noqa: I001  -- import order is load-bearing: `import envcheck` (the
#                    interpreter guard) must run before pandas is imported.
from __future__ import annotations

import envcheck  # noqa: F401  (must precede heavy imports)

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_layer import DataConfig, build_panel, primary_close
from features import FeatureConfig, build_features
from targets import TargetBundle, TargetConfig, build_targets


@dataclass
class AssembledData:
    X: pd.DataFrame  # [T, F]  full causal features
    seq_cols: list[str]  # subset of X used by the temporal encoder
    tb: TargetBundle
    close: pd.Series
    index: pd.DatetimeIndex  # feature rows in use (see require_targets)
    feature_meta: object
    trainable_mask: np.ndarray | None = None  # bool over `index`: every-horizon target defined

    def trainable_positions(self) -> np.ndarray:
        if self.trainable_mask is None:
            return np.arange(len(self.index))
        return np.where(self.trainable_mask)[0]


def assemble(
    feature_cfg: FeatureConfig | None = None,
    target_cfg: TargetConfig | None = None,
    data_cfg: DataConfig | None = None,
    seq_feature_names: Sequence[str] = (),
    require_targets: bool = True,
    panel: pd.DataFrame | None = None,
) -> AssembledData:
    """Assemble features + targets on a shared index.

    require_targets=True  (evaluation): index = feature rows that also have every
        forward-horizon target defined -- the last ~max(horizon) bars drop off.
    require_targets=False (production inference): keep every feature row; the
        tail bars have NaN targets and are excluded from training via
        ``trainable_mask`` but can still be predicted on.
    panel: the market data, when the caller already has it (``build_panel``
        otherwise, which may go out to Yahoo).
    """
    data_cfg = data_cfg or DataConfig()
    feature_cfg = feature_cfg or FeatureConfig()
    target_cfg = target_cfg or TargetConfig()

    if panel is None:
        panel = build_panel(data_cfg)
    close = primary_close(panel, data_cfg)
    X, meta = build_features(panel, feature_cfg)
    tb = build_targets(close, target_cfg)

    if require_targets:
        common = X.index.intersection(tb.usable_index())
    else:
        # every feature row that the price series also covers
        common = X.index.intersection(close.index)
    X = X.loc[common]
    trainable_mask = tb.valid_mask.reindex(common).fillna(False).to_numpy()

    seq_cols = [c for c in seq_feature_names if c in X.columns]
    missing = [c for c in seq_feature_names if c not in X.columns]
    if missing:
        print(
            f"[dataset] {len(missing)} requested seq features absent, using {len(seq_cols)}: "
            f"missing={missing[:6]}{'...' if len(missing) > 6 else ''}"
        )
    if not seq_cols:
        # fall back to the primary return + vol so the encoder always has input
        seq_cols = [c for c in ("mstr_ret_1", "mstr_rv_20", "btc_ret_1") if c in X.columns]

    return AssembledData(
        X=X,
        seq_cols=seq_cols,
        tb=tb,
        close=close,
        index=pd.DatetimeIndex(common),
        feature_meta=meta,
        trainable_mask=trainable_mask,
    )
