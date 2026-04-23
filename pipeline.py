"""
pipeline.py
-----------
Full 2DDHE + FCM enhancement pipeline for single channel and color images.

Two variants:
  1. enhance_channel_no_correction : 2DDHE only (no FCM, for comparison)
  2. enhance_channel               : Full 2DDHE + FCM (proposed method)
  3. enhance_color_image           : Apply proposed method to full RGB image
"""

import numpy as np
from image_io import split_channels, merge_channels
from histogram import (compute_2d_diff_histogram,
                       cdf_from_2d_histogram,
                       uniform_target_cdf)
from equalization import build_mapping_table, apply_mapping
from correction import fcm_correction


def enhance_channel_no_correction(channel, w=7, L=256, verbose=True):
    """
    2DDHE WITHOUT FCM correction  (intermediate result, Fig.3 in paper).

    Steps:
      1. Compute 2D difference histogram
      2. Derive CDF from 2D histogram
      3. Histogram specification against uniform target CDF

    Used to show that 2DDHE alone reduces detail loss compared to plain HE,
    but still has over-enhancement without the FCM correction step.

    channel : (H, W) uint8 array
    Returns : (H, W) uint8 array
    """
    # Step 1: 2D difference histogram
    h2d = compute_2d_diff_histogram(channel, w=w, L=L, verbose=verbose)

    # Step 2: CDF from 2D histogram
    cdf_input = cdf_from_2d_histogram(h2d, L=L)

    # Step 3: Histogram specification (no correction)
    cdf_target = uniform_target_cdf(L=L)
    mapping = build_mapping_table(cdf_input, cdf_target, L=L)
    return apply_mapping(channel, mapping)


def enhance_channel(channel, w=7, c=5, L=256, verbose=True):
    """
    Full 2DDHE + FCM  (proposed method in Wang et al., ICIP 2023).

    Steps:
      1. Compute 2D difference histogram
      2. Derive CDF from 2D histogram
      3. FCM-based CDF correction (membership modification)
      4. Histogram specification with corrected CDF

    channel : (H, W) uint8 array
    w       : neighborhood window size (default 7 as in paper)
    c       : number of FCM clusters (default 5 as in paper)
    Returns : (H, W) uint8 array
    """
    # Step 1: 2D difference histogram
    if verbose:
        print("  Computing 2D difference histogram...")
    h2d = compute_2d_diff_histogram(channel, w=w, L=L, verbose=verbose)

    # Step 2: CDF from 2D histogram
    cdf_input = cdf_from_2d_histogram(h2d, L=L)

    # Step 3: FCM-based CDF correction
    if verbose:
        print("  Applying FCM correction...")
    cdf_corrected = fcm_correction(cdf_input, c=c)

    # Step 4: Histogram specification with corrected CDF
    cdf_target = uniform_target_cdf(L=L)
    mapping = build_mapping_table(cdf_corrected, cdf_target, L=L)
    return apply_mapping(channel, mapping)


def enhance_color_image(img, w=7, c=5, L=256, verbose=True):
    """
    Apply the full 2DDHE+FCM pipeline to a color image.

    Process each RGB channel independently (as specified in paper),
    then merge back to color.

    img     : (H, W, 3) uint8 RGB array
    Returns : (H, W, 3) uint8 RGB array
    """
    r, g, b = split_channels(img)

    if verbose:
        print("Processing R channel...")
    r_enh = enhance_channel(r, w=w, c=c, L=L, verbose=verbose)

    if verbose:
        print("Processing G channel...")
    g_enh = enhance_channel(g, w=w, c=c, L=L, verbose=verbose)

    if verbose:
        print("Processing B channel...")
    b_enh = enhance_channel(b, w=w, c=c, L=L, verbose=verbose)

    return merge_channels(r_enh, g_enh, b_enh)


def enhance_color_image_no_correction(img, w=7, L=256, verbose=True):
    """
    Apply 2DDHE without FCM correction to a color image (intermediate comparison).
    """
    r, g, b = split_channels(img)
    r_enh = enhance_channel_no_correction(r, w=w, L=L, verbose=verbose)
    g_enh = enhance_channel_no_correction(g, w=w, L=L, verbose=verbose)
    b_enh = enhance_channel_no_correction(b, w=w, L=L, verbose=verbose)
    return merge_channels(r_enh, g_enh, b_enh)
