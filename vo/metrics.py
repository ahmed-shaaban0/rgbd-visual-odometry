"""Trajectory error metrics of the TUM RGB-D benchmark."""

from __future__ import annotations

import numpy as np

from .geometry import kabsch, se3_inv, so3_log


def align(est, gt):
    """Rigid alignment (no scale) of the estimated positions to the ground truth."""
    r, t = kabsch(est[:, :3, 3], gt[:, :3, 3])
    out = est.copy()
    out[:, :3, :3] = r @ est[:, :3, :3]
    out[:, :3, 3] = est[:, :3, 3] @ r.T + t
    return out


def ate(est, gt):
    """Absolute trajectory error: RMSE of position after alignment, in metres."""
    d = align(est, gt)[:, :3, 3] - gt[:, :3, 3]
    return float(np.sqrt((d**2).sum(1).mean()))


def rpe(est, gt, stamps, delta=1.0):
    """Relative pose error over `delta` seconds: RMSE of drift in m and degrees."""
    j = np.searchsorted(stamps, stamps + delta)
    i = np.flatnonzero(j < len(stamps))
    trans, rot = [], []
    for a, b in zip(i, j[i]):
        e = se3_inv(se3_inv(gt[a]) @ gt[b]) @ (se3_inv(est[a]) @ est[b])
        trans.append(np.linalg.norm(e[:3, 3]))
        rot.append(np.degrees(np.linalg.norm(so3_log(e[:3, :3]))))
    return float(np.sqrt(np.mean(np.square(trans)))), float(np.sqrt(np.mean(np.square(rot))))


def path_length(gt):
    return float(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1).sum())
