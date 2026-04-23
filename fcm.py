"""
fcm.py
------
Fuzzy C-Means (FCM) clustering from scratch using NumPy.

Used to cluster the CDF values before cumulative distribution correction.
Note: The "samples" being clustered are the 256 CDF values — NOT image pixels.

Reference: Dunn (1973), Bezdek (1981)
"""

import numpy as np


def fcm_cluster(data, c=5, d=2, max_iter=200, epsilon=1e-6):
    """
    Fuzzy C-Means clustering for 1D scalar data.

    Unlike hard clustering (K-Means), each sample has a SOFT membership
    in every cluster — a float in [0,1] where all cluster memberships sum to 1.
    This produces smooth, gradual correction rather than abrupt changes.

    Algorithm:
        1. Initialize cluster centers V evenly across data range
        2. Update membership matrix U using distance-based formula
        3. Update cluster centers V as weighted average of samples
        4. Repeat 2-3 until change in U < epsilon

    Parameters:
        data     : (n,) 1D float array of samples to cluster (CDF values, n=256)
        c        : number of clusters (default 5 as in paper)
        d        : fuzzification parameter (default 2, standard choice)
        max_iter : maximum number of iterations
        epsilon  : convergence threshold on membership matrix change

    Returns:
        U : (n, c) membership matrix — U[k, i] = membership of sample k in cluster i
        V : (c,)  cluster centers (sorted ascending)
    """
    n = len(data)
    # Exponent in membership update: 2/(d-1) = 2.0 when d=2
    exp = 2.0 / (d - 1)

    # ── Initialize cluster centers evenly spaced across data range ──
    v_min, v_max = data.min(), data.max()
    if v_min == v_max:
        # Degenerate case: all values the same
        V = np.full(c, v_min)
        U = np.ones((n, c), dtype=np.float64) / c
        return U, V

    V = np.linspace(v_min, v_max, c)   # (c,)
    U = np.zeros((n, c), dtype=np.float64)

    for iteration in range(max_iter):
        U_old = U.copy()

        # ── Step 1: Update Membership Matrix U ──────────────────────────
        # dist[k, i] = |data[k] - V[i]|  →  shape (n, c)
        dist = np.abs(data[:, np.newaxis] - V[np.newaxis, :])

        # Identify samples that exactly coincide with a cluster center
        zero_dist_rows = np.any(dist == 0, axis=1)   # (n,) bool

        # For all samples (handle zero-distance rows after):
        # u[k,i] = 1 / sum_j( (dist[k,i] / dist[k,j])^exp )
        # Expand: ratio[k, i, j] = dist[k,i] / dist[k,j]  →  (n, c, c)
        dist_safe = dist.copy()
        dist_safe[dist_safe == 0] = 1e-12   # prevent division by zero

        # ratio[k, i, j] = dist_safe[k, i] / dist_safe[k, j]
        ratio = (dist_safe[:, :, np.newaxis] /      # (n, c, 1)
                 dist_safe[:, np.newaxis, :])        # (n, 1, c)
        # ratio shape: (n, c, c)

        # U[k, i] = 1 / sum_j ratio[k, i, j]^exp
        U = 1.0 / np.sum(ratio ** exp, axis=2)      # (n, c)

        # Hard assignment for exact-match rows (avoids 0/0 edge case)
        for k in np.where(zero_dist_rows)[0]:
            matching = np.where(dist[k] == 0)[0]
            U[k] = 0.0
            U[k, matching[0]] = 1.0                 # assign to first match

        # ── Step 2: Update Cluster Centers V ────────────────────────────
        # v[i] = sum_k( u[k,i]^d * data[k] ) / sum_k( u[k,i]^d )
        U_d = U ** d                                 # (n, c)
        denom = U_d.sum(axis=0)                      # (c,)
        nonzero = denom > 0
        V[nonzero] = (U_d[:, nonzero] * data[:, np.newaxis]).sum(axis=0)[nonzero] / denom[nonzero]

        # ── Check Convergence ────────────────────────────────────────────
        if np.max(np.abs(U - U_old)) < epsilon:
            break

    # Sort cluster centers ascending for consistent comparison in correction
    sort_idx = np.argsort(V)
    V = V[sort_idx]
    U = U[:, sort_idx]

    return U, V
