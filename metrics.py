"""
metrics.py
----------
Image quality evaluation metrics from scratch.

Implements:
  1. MV  — Mean Value (brightness)
  2. EME — Measure of Enhancement (local contrast)

Both metrics from:
  Agaian et al., IEEE TIP, 2007.
"""

import numpy as np


def mean_value(img):
    """
    MV — Mean Value: measures overall brightness of the image.

    Higher MV = brighter image.
    For dark images, MV is very low (< 10).
    After good enhancement, MV should increase significantly.

    img : (H, W) or (H, W, 3) uint8 array
    Returns: float
    """
    return float(np.mean(img.astype(np.float64)))


def eme(img, block_size=16):
    """
    EME — Measure of Enhancement.

    Measures local contrast by dividing the image into blocks and computing
    the log ratio of max to min intensity in each block.

        EME = (2 / (k1 * k2)) * sum_{blocks} 20 * |log10(I_max / I_min)|

    where k1, k2 are the number of blocks in each dimension.

    Higher EME = stronger local contrast = better enhancement.

    img        : (H, W) or (H, W, 3) uint8 array
                 If color, computes EME on luminance (mean of channels)
    block_size : side length of each block in pixels (default 16)
    Returns    : float
    """
    # Convert to grayscale-like (luminance) if color
    if img.ndim == 3:
        gray = img.astype(np.float64).mean(axis=2)
    else:
        gray = img.astype(np.float64)

    H, W = gray.shape
    n_by = H // block_size
    n_bx = W // block_size

    if n_by == 0 or n_bx == 0:
        return 0.0

    # Use only complete blocks
    gray_crop = gray[:n_by * block_size, :n_bx * block_size]

    # Reshape into blocks: (n_by, n_bx, block_size, block_size)
    blocks = gray_crop.reshape(n_by, block_size, n_bx, block_size)
    blocks = blocks.transpose(0, 2, 1, 3)            # (n_by, n_bx, block_h, block_w)
    blocks = blocks.reshape(n_by, n_bx, -1)          # (n_by, n_bx, block_size^2)

    # Max and min per block
    b_max = blocks.max(axis=2).astype(np.float64)    # (n_by, n_bx)
    b_min = blocks.min(axis=2).astype(np.float64)    # (n_by, n_bx)

    # Avoid log(0): replace 0 min with 1.0 (log ratio becomes smaller, not infinite)
    b_min = np.maximum(b_min, 1.0)
    b_max = np.maximum(b_max, 1.0)

    # EME formula
    log_ratio = 20.0 * np.abs(np.log10(b_max / b_min))    # (n_by, n_bx)
    eme_val = (2.0 / (n_by * n_bx)) * log_ratio.sum()

    return float(eme_val)


def compute_all_metrics(img):
    """
    Compute all metrics for an image and return as a dict.

    img : (H, W, 3) uint8 RGB array
    Returns: {'MV': float, 'EME': float}
    """
    return {
        'MV':  round(mean_value(img), 2),
        'EME': round(eme(img), 2),
    }
