"""Validate raw scores before greedy choice or scientific masking."""
import torch


def check_raw_logits(logits):
    best=logits.amax(dim=-1)
    # The maximum propagates NaN and +inf. A row of only -inf has no support.
    if not torch.isfinite(best).all():
        raise ValueError('Invalid raw logits: NaN, positive infinity or empty vocabulary support')
