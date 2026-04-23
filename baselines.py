"""
baselines.py
------------
Baseline enhancement methods implemented from scratch using NumPy.

Implements:
  1. HE   — Standard Histogram Equalization
  2. BBHE — Brightness-Preserving Bi-Histogram Equalization (Kim, 1997)
  3. CLAHE — Contrast Limited Adaptive Histogram Equalization (Zuiderveld, 1994)
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────

def _compute_hist(channel, L=256):
    """Compute 1D histogram from scratch."""
    hist = np.zeros(L, dtype=np.float64)
    np.add.at(hist, channel.ravel().astype(np.int32), 1.0)
    return hist


def _hist_to_mapping(hist, out_min=0, out_max=255, L=256):
    """
    Convert histogram to a grey-level mapping via CDF.
    Maps input grey levels so they span [out_min, out_max].
    """
    total = hist.sum()
    if total == 0:
        return np.arange(L, dtype=np.uint8)
    cdf = np.cumsum(hist / total)
    cdf /= cdf[-1]                                  # normalize to [0, 1]
    out_range = out_max - out_min
    mapping = np.round(out_min + out_range * cdf).astype(np.uint8)
    return mapping


# ─────────────────────────────────────────────────────────────────────
# 1. Standard Histogram Equalization (HE)
# ─────────────────────────────────────────────────────────────────────

def histogram_equalization(channel, L=256):
    """
    Standard HE: stretches grey levels to span [0, 255] uniformly.

    Formula: output[m] = round((L-1) * CDF[m])

    Drawback on dark images: CDF is very steep near 0, so many dark
    grey levels map to very high output → extreme over-enhancement.

    channel : (H, W) uint8 array
    Returns : (H, W) uint8 array
    """
    hist = _compute_hist(channel, L)
    mapping = _hist_to_mapping(hist, out_min=0, out_max=L - 1, L=L)
    return mapping[channel.astype(np.int32)].astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────
# 2. Brightness-Preserving Bi-Histogram Equalization (BBHE)
# ─────────────────────────────────────────────────────────────────────

def bbhe(channel, L=256):
    """
    BBHE (Kim 1997): Preserves mean brightness by splitting histogram at mean.

    Algorithm:
      1. Compute mean grey level μ
      2. Lower sub-image: pixels ≤ μ  →  equalize within [0, μ]
      3. Upper sub-image: pixels > μ  →  equalize within [μ+1, 255]

    This prevents the overall brightness from shifting too much.

    channel : (H, W) uint8 array
    Returns : (H, W) uint8 array
    """
    mu = int(np.round(np.mean(channel)))
    mu = np.clip(mu, 1, L - 2)                      # avoid edge cases
    result = np.zeros_like(channel, dtype=np.uint8)

    # ── Lower half: pixels ≤ μ, mapped to [0, μ] ──
    hist_l = np.zeros(L, dtype=np.float64)
    lower_vals = channel[channel <= mu].astype(np.int32)
    if len(lower_vals) > 0:
        np.add.at(hist_l, lower_vals, 1.0)
        mapping_l = _hist_to_mapping(hist_l, out_min=0, out_max=mu, L=L)
        mask_l = channel <= mu
        result[mask_l] = mapping_l[channel[mask_l].astype(np.int32)]

    # ── Upper half: pixels > μ, mapped to [μ+1, 255] ──
    hist_u = np.zeros(L, dtype=np.float64)
    upper_vals = channel[channel > mu].astype(np.int32)
    if len(upper_vals) > 0:
        np.add.at(hist_u, upper_vals, 1.0)
        mapping_u = _hist_to_mapping(hist_u, out_min=mu + 1, out_max=L - 1, L=L)
        mask_u = channel > mu
        result[mask_u] = mapping_u[channel[mask_u].astype(np.int32)]

    return result


# ─────────────────────────────────────────────────────────────────────
# 3. Contrast Limited Adaptive Histogram Equalization (CLAHE)
# ─────────────────────────────────────────────────────────────────────

def clahe(channel, tile_size=16, clip_limit=40, L=256):
    """
    CLAHE (Zuiderveld, 1994): Local HE with contrast clipping.

    Algorithm:
      1. Divide image into non-overlapping tiles of size tile_size × tile_size
      2. For each tile, compute histogram
      3. Clip histogram at clip_limit (limit local contrast amplification)
      4. Redistribute excess counts uniformly across all grey levels
      5. Compute mapping (CDF) for each tile
      6. For each pixel, interpolate between the 4 surrounding tile mappings
         (bilinear interpolation → smooth transitions between tiles)

    Parameters:
      tile_size  : side length of each tile in pixels (default 16)
      clip_limit : max histogram count per bin before clipping (default 40)

    channel : (H, W) uint8 array
    Returns : (H, W) uint8 array
    """
    H, W = channel.shape

    # Number of complete tiles
    n_ty = max(1, H // tile_size)
    n_tx = max(1, W // tile_size)

    # ── Step 1-5: Compute mapping for every tile ──
    tile_maps = np.zeros((n_ty, n_tx, L), dtype=np.float64)

    for ty in range(n_ty):
        for tx in range(n_tx):
            y0, y1 = ty * tile_size, min((ty + 1) * tile_size, H)
            x0, x1 = tx * tile_size, min((tx + 1) * tile_size, W)
            tile = channel[y0:y1, x0:x1]

            # Compute histogram for this tile
            hist = np.zeros(L, dtype=np.float64)
            np.add.at(hist, tile.ravel().astype(np.int32), 1.0)

            # Clip and redistribute excess
            excess = np.maximum(hist - clip_limit, 0.0).sum()
            hist = np.minimum(hist, float(clip_limit))
            hist += excess / L                       # spread excess uniformly

            # Build mapping: CDF → output grey levels
            total = hist.sum()
            if total > 0:
                cdf = np.cumsum(hist / total)
                cdf /= cdf[-1]
                tile_maps[ty, tx] = np.round((L - 1) * cdf)
            else:
                tile_maps[ty, tx] = np.arange(L, dtype=np.float64)

    # ── Step 6: Bilinear interpolation across tiles (vectorized) ──
    # For each pixel (y, x), find the surrounding 4 tile centers and interpolate

    # Tile center coordinates in pixel space
    # Center of tile (ty, tx) is at ((ty + 0.5) * tile_size, (tx + 0.5) * tile_size)
    y_coords = np.arange(H, dtype=np.float64)   # (H,)
    x_coords = np.arange(W, dtype=np.float64)   # (W,)

    # Fractional tile index for each pixel
    ty_f = (y_coords / tile_size) - 0.5         # (H,)
    tx_f = (x_coords / tile_size) - 0.5         # (W,)

    # Surrounding tile indices (floor and ceil, clamped to valid range)
    ty0 = np.clip(np.floor(ty_f).astype(np.int32), 0, n_ty - 1)   # (H,)
    ty1 = np.clip(ty0 + 1,                         0, n_ty - 1)   # (H,)
    tx0 = np.clip(np.floor(tx_f).astype(np.int32), 0, n_tx - 1)   # (W,)
    tx1 = np.clip(tx0 + 1,                         0, n_tx - 1)   # (W,)

    # Interpolation weights (fractional part, clamped to [0,1])
    wy = np.clip(ty_f - np.floor(ty_f), 0.0, 1.0)   # (H,)
    wx = np.clip(tx_f - np.floor(tx_f), 0.0, 1.0)   # (W,)

    # Pixel values as integer indices into the mapping table
    pv = channel.astype(np.int32)                    # (H, W)

    # Retrieve tile mappings for all 4 surrounding tiles simultaneously
    # Advanced indexing: tile_maps[ty, tx, pixel_value]
    m00 = tile_maps[ty0[:, np.newaxis], tx0[np.newaxis, :], pv]   # (H, W)
    m01 = tile_maps[ty0[:, np.newaxis], tx1[np.newaxis, :], pv]   # (H, W)
    m10 = tile_maps[ty1[:, np.newaxis], tx0[np.newaxis, :], pv]   # (H, W)
    m11 = tile_maps[ty1[:, np.newaxis], tx1[np.newaxis, :], pv]   # (H, W)

    # Bilinear interpolation
    wy_c = wy[:, np.newaxis]     # (H, 1)
    wx_c = wx[np.newaxis, :]     # (1, W)

    result = ((1 - wy_c) * (1 - wx_c) * m00 +
              (1 - wy_c) *      wx_c  * m01 +
                   wy_c  * (1 - wx_c) * m10 +
                   wy_c  *      wx_c  * m11)

    return np.clip(np.round(result), 0, L - 1).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────
# Apply any baseline to a full color image (channel by channel)
# ─────────────────────────────────────────────────────────────────────

def apply_to_color(img, method, **kwargs):
    """
    Apply a channel-wise enhancement method to a color image.

    img    : (H, W, 3) uint8 RGB array
    method : function(channel, **kwargs) → (H, W) uint8
    Returns: (H, W, 3) uint8 array
    """
    from image_io import split_channels, merge_channels
    r, g, b = split_channels(img)
    return merge_channels(
        method(r, **kwargs),
        method(g, **kwargs),
        method(b, **kwargs)
    )
