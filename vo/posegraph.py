"""Loop closure and pose-graph optimisation over keyframes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .geometry import adjoint, se3_exp, se3_inv, se3_log, skew


@dataclass
class Edge:
    i: int
    j: int
    t_ij: np.ndarray  # measured pose of keyframe j in the frame of keyframe i
    weight: float = 1.0
    loop: bool = False


def _right_jacobian_inv(xi):
    """First-order-accurate inverse right Jacobian of SE(3): I + ad(xi) / 2."""
    ad = np.zeros((6, 6))
    ad[:3, :3] = ad[3:, 3:] = skew(xi[3:])
    ad[:3, 3:] = skew(xi[:3])
    return np.eye(6) + 0.5 * ad


def optimize(poses, edges, iters=30, rot_weight=4.0, huber=0.05, tol=1e-8):
    """Gauss-Newton with sparse normal equations. Pose 0 is fixed. Loop edges get a Huber kernel.

    Residual r = log(T_ij^-1 T_i^-1 T_j), update T <- T exp(d).
    """
    poses = [p.copy() for p in poses]
    n = len(poses)
    info = np.diag([1.0] * 3 + [rot_weight] * 3)
    history = []
    for _ in range(iters):
        rows, cols, vals = [], [], []
        b = np.zeros(6 * n)
        cost = 0.0
        for e in edges:
            rel = se3_inv(poses[e.i]) @ poses[e.j]
            r = se3_log(se3_inv(e.t_ij) @ rel)
            jr = _right_jacobian_inv(r)
            jj, ji = jr, -jr @ adjoint(se3_inv(rel))
            norm = np.sqrt(r @ info @ r)
            w = e.weight * (min(1.0, huber / max(norm, 1e-12)) if e.loop else 1.0)
            cost += w * norm**2
            for a, ja in ((e.i, ji), (e.j, jj)):
                b[6 * a : 6 * a + 6] -= w * ja.T @ info @ r
                for c, jc in ((e.i, ji), (e.j, jj)):
                    h = w * ja.T @ info @ jc
                    rr, cc = np.meshgrid(range(6 * a, 6 * a + 6), range(6 * c, 6 * c + 6), indexing="ij")
                    rows.append(rr.ravel())
                    cols.append(cc.ravel())
                    vals.append(h.ravel())
        h = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(6 * n, 6 * n))
        h = h[6:, 6:] + 1e-9 * sp.eye(6 * n - 6, format="csc")
        d = np.concatenate([np.zeros(6), spsolve(h, b[6:])])
        poses = [p @ se3_exp(d[6 * k : 6 * k + 6]) for k, p in enumerate(poses)]
        history.append(cost)
        if np.linalg.norm(d) < tol * n:
            break
    return poses, history


def find_loops(result, extractor, rng, min_gap=15, max_dist=1.5, max_angle=1.0, min_inliers=40, per_kf=2):
    """Match each keyframe against older keyframes that the current estimate places nearby.

    Only the estimated trajectory is used to propose candidates, never the ground truth.
    A candidate counts when RANSAC finds at least `min_inliers` geometrically consistent matches.
    """
    kfs = result.keyframes
    pose = [result.poses[k] for k in kfs]
    loops = []
    for j in range(min_gap, len(kfs)):
        cand = []
        for i in range(0, j - min_gap):
            d = np.linalg.norm(pose[i][:3, 3] - pose[j][:3, 3])
            angle = np.arccos(np.clip(pose[i][:3, 2] @ pose[j][:3, 2], -1, 1))  # between viewing directions
            if d < max_dist and angle < max_angle:
                cand.append((d + 0.5 * angle, i))
        found = 0
        for _, i in sorted(cand)[:6]:
            t_ji, inl = extractor.relative_pose(result.kf_frames[i], result.kf_frames[j], rng)
            if t_ji is not None and inl >= min_inliers:
                loops.append(Edge(i, j, se3_inv(t_ji), weight=min(1.0, inl / 100), loop=True))
                found += 1
                if found == per_kf:
                    break
    return loops


def close_loops(result, extractor, seed=0):
    """Returns corrected poses for every frame and the accepted loop edges."""
    rng = np.random.default_rng(seed)
    loops = find_loops(result, extractor, rng)
    if not loops:
        return result.poses.copy(), loops
    kfs = result.keyframes
    pose = [result.poses[k] for k in kfs]
    odom = [Edge(k, k + 1, se3_inv(pose[k]) @ pose[k + 1]) for k in range(len(kfs) - 1)]
    new, _ = optimize(pose, odom + loops)
    out = np.empty_like(result.poses)
    for n in range(len(out)):  # ordinary frames move rigidly with their keyframe
        r = result.ref[n]
        out[n] = new[r] @ se3_inv(pose[r]) @ result.poses[n]
    return out, loops
