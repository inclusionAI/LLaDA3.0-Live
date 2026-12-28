# SPDX-License-Identifier: Apache-2.0
"""Clover pending-token state on the native synchronous V2 scheduler."""

from dataclasses import dataclass

import torch

from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.spec_info import SpecInputType


@dataclass
class CloverDraftInput(DFlashDraftInputV2):
    def __post_init__(self):
        super().__post_init__()
        self.spec_input_type = SpecInputType.CLOVER_DRAFT

    @classmethod
    def from_tokens(cls, bonus_tokens, new_seq_lens):
        bs, device = bonus_tokens.numel(), bonus_tokens.device
        return cls(
            topk_p=torch.empty((bs, 0), device=device),
            topk_index=torch.empty((bs, 0), dtype=torch.int64, device=device),
            bonus_tokens=bonus_tokens.clone(),
            new_seq_lens=new_seq_lens.clone(),
            hidden_states=torch.empty((bs, 0), device=device),
        )


@dataclass
class CloverVerifyInput(DFlashVerifyInput):
    capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.NULL

    def __post_init__(self):
        super().__post_init__()
        self.spec_input_type = SpecInputType.CLOVER_VERIFY
