"""
correction.py
-------------
FCM-based Cumulative Distribution Correction (Section 3.2 of paper).

Three steps:
  1. FCM clustering of CDF values
  2. Membership matrix modification
  3. CDF correction using modified memberships
"""

import numpy as np
from fcm import fcm_cluster


def modify_membership(U, cdf, V):
    """
    Membership Matrix Modification  (Equation 10 in paper).

    For each sample k (CDF value) and each cluster i:
        If cdf[k] <= V[i]  →  u'[k, i] = u[k, i]        (keep as-is)
        If cdf[k] >  V[i]  →  u'[k, i] = 2 - u[k, i]    (flip)

    Intuition:
        When a CDF value is ABOVE a cluster center, the dark-image CDF
        is "too high" relative to that cluster. Flipping the membership
        (2 - u) reduces the effective weight of high-CDF regions after
        normalization, pulling the corrected CDF closer to uniform.

    U   : (n, c) membership matrix from FCM
    cdf : (n,)   CDF values (same data that was clustered)
    V   : (c,)   cluster centers (sorted ascending)
    Returns: U_mod (n, c) modified membership matrix
    """
    U_mod = U.copy()
    n, c = U.shape

    for i in range(c):
        # For all samples where CDF value exceeds this cluster's center
        above = cdf > V[i]                          # (n,) bool
        U_mod[above, i] = 2.0 - U[above, i]

    return U_mod


def correct_cdf(cdf, U_mod, c):
    """
    Cumulative Distribution Correction  (Equation 11 in paper).

        p'_I(k) = [ sum_{i=1}^{c}  p_I(k) * u'_{ik} ]  /  c
                = p_I(k)  *  mean_i( u'_{ik} )

    The corrected CDF value at each grey level k is the original CDF value
    scaled by the mean of the modified memberships at that point.

    For dark images:
        - Low grey levels have high p_I (steep CDF) → most memberships are
          flipped (2-u), but after normalization the relative weight of
          high-CDF points decreases → corrected CDF is flatter (closer to uniform)

    cdf   : (n,) original CDF values
    U_mod : (n, c) modified membership matrix
    c     : number of clusters
    Returns: corrected_cdf (n,) float64, normalized to [0, 1]
    """
    # For each sample k: p'_I(k) = p_I(k) * sum_i(u'_ik) / c
    # Shape: (n, c) * (n, 1)  →  sum over axis=1  →  (n,)
    scale = U_mod.sum(axis=1) / c                   # (n,) mean modified membership
    corrected = cdf * scale                         # (n,) element-wise

    # Normalize to [0, 1] so it can be used as a valid CDF in mapping
    c_max = corrected.max()
    if c_max > 0:
        corrected = corrected / c_max

    # Ensure non-decreasing (monotonic) — required for stable CDF matching
    corrected = np.maximum.accumulate(corrected)
    corrected = corrected / corrected[-1]           # re-normalize after monotonic fix

    return corrected


def fcm_correction(cdf, c=5):
    """
    Full FCM-based cumulative distribution correction pipeline.

    Runs all three steps:
        1. Cluster CDF values with FCM
        2. Modify membership matrix
        3. Correct and normalize CDF

    cdf : (L,) float64 array — input CDF from 2D difference histogram
    c   : number of clusters (default 5 as in paper)
    Returns: corrected_cdf (L,) float64 array, values in [0, 1]
    """
    # Step 1: FCM clustering of CDF values
    U, V = fcm_cluster(cdf, c=c, d=2)

    # Step 2: Modify membership matrix
    U_mod = modify_membership(U, cdf, V)

    # Step 3: Correct CDF
    corrected = correct_cdf(cdf, U_mod, c)

    return corrected
