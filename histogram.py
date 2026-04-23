"""
histogram.py
------------
All histogram computations from scratch using NumPy.
Implements:
  - 1D histogram
  - 2D Difference Histogram (Wang et al., ICIP 2023)
  - CDF from 2D histogram
  - CDF from 1D histogram
"""

import numpy as np


# ─────────────────────────────────────────────
# 1D Histogram
# ─────────────────────────────────────────────

def compute_1d_histogram(channel, L=256):
    """
    Compute 1D histogram of a single-channel image from scratch.

    For each grey level g in [0, L-1], count how many pixels have that value.

    channel : (H, W) uint8 array
    L       : number of grey levels (default 256)
    Returns : hist (L,) float64 array of pixel counts
    """
    hist = np.zeros(L, dtype=np.float64)
    flat = channel.ravel().astype(np.int32)
    # np.add.at is basic array indexing — not an image processing function
    np.add.at(hist, flat, 1.0)
    return hist


# ─────────────────────────────────────────────
# 2D Difference Histogram  (core of the paper)
# ─────────────────────────────────────────────

def compute_2d_diff_histogram(channel, w=7, L=256, verbose=True):
    """
    Compute 2D Difference Histogram as defined in Wang et al., ICIP 2023.

    For each pixel (i,j) and each neighbor (i+dk, j+dl) inside a w×w window:
      - If pixel_value != neighbor_value  →  h2d[pixel_val, neighbor_val] += |pixel_val - neighbor_val|
      - If pixel_value == neighbor_value  →  ignored  (weight = 0, same-value pairs excluded)

    Why exclude same-value pairs?
      In dark images, most pixels share the same near-zero value.
      These same-value pairs dominate the histogram and mask detail information.
      By removing them, the histogram reflects ONLY local contrast, which is
      where texture and detail live.

    channel : (H, W) uint8 array
    w       : window size, must be odd (default 7 as in paper)
    L       : number of grey levels (default 256)
    verbose : print progress (useful since this step takes a few seconds)
    Returns : h2d (L, L) float64 array
    """
    H, W = channel.shape
    half_w = w // 2
    h2d = np.zeros((L, L), dtype=np.float64)

    # Pad image with edge values to handle image borders cleanly
    padded = np.pad(channel.astype(np.int32), half_w, mode='edge')
    img_int = channel.astype(np.int32)

    # Total offsets = w*w - 1  (all neighbors, excluding center)
    offsets = [
        (dk, dl)
        for dk in range(-half_w, half_w + 1)
        for dl in range(-half_w, half_w + 1)
        if not (dk == 0 and dl == 0)
    ]
    total = len(offsets)  # = w*w - 1 = 48 for w=7

    for idx, (dk, dl) in enumerate(offsets):
        if verbose and idx % 10 == 0:
            print(f"  2D histogram: offset {idx+1}/{total} ...", flush=True)

        # Extract neighbor patch for this offset
        neighbor = padded[half_w + dk : half_w + dk + H,
                          half_w + dl : half_w + dl + W]  # (H, W)

        # Keep only DIFFERENT-value pairs  (paper's key modification)
        diff_mask = img_int != neighbor                   # (H, W) bool

        if not np.any(diff_mask):
            continue

        p_vals = img_int[diff_mask]                       # pixel grey levels
        n_vals = neighbor[diff_mask]                      # neighbor grey levels
        weights = np.abs(p_vals - n_vals).astype(np.float64)  # |g_m - g_n|

        # Map 2D index (pixel_val, neighbor_val) to flat index
        flat_idx = p_vals * L + n_vals

        # np.bincount is just weighted counting — much faster than np.add.at
        counts = np.bincount(flat_idx, weights=weights, minlength=L * L)
        h2d += counts.reshape(L, L)

    return h2d


# ─────────────────────────────────────────────
# CDF Computation
# ─────────────────────────────────────────────

def cdf_from_2d_histogram(h2d, L=256):
    """
    Derive a 1D CDF from the 2D difference histogram.

    Step 1 — Collapse 2D to 1D by summing each row:
        marginal[m] = sum_n h2d[m, n]
      This gives: "total weighted difference activity involving grey level m"
      Grey levels involved in high-contrast neighborhoods get higher weight.
      Grey levels in flat regions (same-value pairs already removed) → weight 0.

    Step 2 — Normalize to probability distribution.
    Step 3 — Cumulative sum → CDF.

    h2d : (L, L) float64 array (2D difference histogram)
    Returns : cdf (L,) float64 array, values in [0, 1]
    """
    # Sum rows to get marginal distribution
    marginal = h2d.sum(axis=1)           # (L,)

    total = marginal.sum()
    if total == 0:
        # Fallback: uniform CDF (image has no local contrast at all)
        return np.linspace(1.0 / L, 1.0, L)

    prob = marginal / total              # normalize to probability
    cdf = np.cumsum(prob)                # cumulative sum
    cdf = cdf / cdf[-1]                  # ensure it ends exactly at 1.0
    return cdf


def cdf_from_1d_histogram(hist, L=256):
    """
    Compute CDF from a 1D histogram.
    Used by baseline methods (HE, BBHE).

    hist    : (L,) float64 histogram
    Returns : cdf (L,) float64 array, values in [0, 1]
    """
    total = hist.sum()
    if total == 0:
        return np.linspace(1.0 / L, 1.0, L)
    prob = hist / total
    cdf = np.cumsum(prob)
    cdf = cdf / cdf[-1]
    return cdf


def uniform_target_cdf(L=256):
    """
    Target CDF for histogram equalization: p_O(m') = m'/L
    This is the "ideal" uniform distribution.
    Returns : (L,) float64 array
    """
    return np.arange(1, L + 1, dtype=np.float64) / L
