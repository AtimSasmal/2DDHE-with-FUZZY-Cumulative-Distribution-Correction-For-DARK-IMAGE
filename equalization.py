"""
equalization.py
---------------
Histogram specification (CDF matching) from scratch.

This is the core equalization step used by both:
  - Standard 2DDHE (before FCM correction)
  - Proposed 2DDHE+FCM (after FCM correction)
"""

import numpy as np


def build_mapping_table(cdf_input, cdf_target, L=256):
    """
    Build a grey-level mapping table by CDF matching (histogram specification).

    For each input grey level m, find the output grey level m' such that:
        m' = argmin_{i in [0,L-1]}  |cdf_input[m] - cdf_target[i]|

    This is the standard histogram specification formula (Eq. 6 in the paper).
    It maps input grey levels to output grey levels so that the output
    distribution matches the target distribution as closely as possible.

    cdf_input  : (L,) input CDF
    cdf_target : (L,) target CDF (usually uniform)
    Returns    : mapping (L,) uint8 array — lookup table
    """
    L = len(cdf_input)
    mapping = np.zeros(L, dtype=np.uint8)

    for m in range(L):
        # Find the output level whose CDF value is closest to input CDF value
        diff = np.abs(cdf_input[m] - cdf_target)
        mapping[m] = int(np.argmin(diff))

    return mapping


def apply_mapping(channel, mapping):
    """
    Apply a grey-level mapping (lookup table) to a channel image.

    channel : (H, W) uint8 array
    mapping : (L,) uint8 array  (lookup table built by build_mapping_table)
    Returns : (H, W) uint8 array — enhanced channel
    """
    return mapping[channel.astype(np.int32)].astype(np.uint8)
