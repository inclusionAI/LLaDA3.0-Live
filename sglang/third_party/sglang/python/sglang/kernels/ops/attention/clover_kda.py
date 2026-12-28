"""Eager Clover preview oracle for KDA; persistent caches are read-only."""

import torch
import torch.nn.functional as F


def clover_conv_preview(inputs, conv_state, left_weight, right_weight, bias=None):
    """[B,T,C], [B,W-1,C], [C,W], [C,W-1] -> [B,T,C]."""
    batch, length, channels = inputs.shape
    width = left_weight.shape[-1]
    if conv_state.shape != (batch, width - 1, channels):
        raise ValueError("Clover conv state must have KDA [B,W-1,C] layout")
    if right_weight.shape != (channels, width - 1):
        raise ValueError("Clover right conv must have W-1 future taps")
    dtype = torch.float64 if inputs.dtype == torch.float64 else torch.float32
    current = inputs.to(dtype).transpose(1, 2)
    prefix = conv_state.to(dtype).transpose(1, 2)
    left = F.conv1d(
        torch.cat((prefix, current), -1),
        left_weight.to(dtype).unsqueeze(1),
        None if bias is None else bias.to(dtype),
        groups=channels,
    )
    if width > 1:
        future = F.pad(current, (0, width - 1))[..., 1:]
        left = left + F.conv1d(
            future, right_weight.to(dtype).unsqueeze(1), groups=channels
        )
    return F.silu(left).transpose(1, 2).to(inputs.dtype)


def clover_exact_accept(logits, candidates):
    """Continuous accepted drafts, bonus token, padded emitted tokens.

    Row j verifies candidate j+1. Commit r+1 INPUT states; the bonus is pending.
    """
    if logits.ndim != 3 or candidates.shape != logits.shape[:2]:
        raise ValueError("expected logits [B,T,V] and candidates [B,T]")
    target = logits.argmax(-1)
    matches = candidates[:, 1:] == target[:, :-1]
    accepted = matches.to(torch.int32).cumprod(-1).sum(-1).to(torch.int32)
    rows = torch.arange(logits.shape[0], device=logits.device)
    bonus = target[rows, accepted.long()]
    offsets = torch.arange(candidates.shape[1], device=logits.device)[None]
    shifted = torch.cat((candidates[:, 1:], bonus[:, None]), -1)
    emitted = torch.where(offsets < accepted[:, None], shifted, bonus[:, None])
    return accepted, bonus, emitted
