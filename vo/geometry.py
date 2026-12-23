"""SE(3) utilities, camera model and robust relative-pose estimation, in NumPy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------- Lie group
def skew(w):
    w = np.asarray(w)
    o = np.zeros(w.shape[:-1])
    x, y, z = w[..., 0], w[..., 1], w[..., 2]
    return np.stack([np.stack([o, -z, y], -1), np.stack([z, o, -x], -1), np.stack([-y, x, o], -1)], -2)


def se3_exp(xi):
    """xi = [rho, phi] (translation part first) -> 4x4 matrix."""
    rho, phi = np.asarray(xi[:3], float), np.asarray(xi[3:], float)
    th = np.linalg.norm(phi)
    k = skew(phi)
    if th < 1e-8:
        r, v = np.eye(3) + k + 0.5 * k @ k, np.eye(3) + 0.5 * k + k @ k / 6
    else:
        a, b, c = np.sin(th) / th, (1 - np.cos(th)) / th**2, (th - np.sin(th)) / th**3
        r, v = np.eye(3) + a * k + b * k @ k, np.eye(3) + b * k + c * k @ k
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, v @ rho
    return t


def so3_log(r):
    cos = np.clip((np.trace(r) - 1) / 2, -1.0, 1.0)
    th = np.arccos(cos)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if th < 1e-7:
        return 0.5 * w
    if np.pi - th < 1e-5:  # near pi the antisymmetric part vanishes: use the symmetric part
        s = (r + np.eye(3)) / 2
        i = int(np.argmax(np.diag(s)))
        axis = s[:, i] / np.sqrt(s[i, i])
        return th * axis * (1.0 if axis @ w >= 0 else -1.0)
    return th / (2 * np.sin(th)) * w


def se3_log(t):
    phi = so3_log(t[:3, :3])
    th = np.linalg.norm(phi)
    k = skew(phi)
    if th < 1e-7:
        v_inv = np.eye(3) - 0.5 * k + k @ k / 12
    else:
        v_inv = np.eye(3) - 0.5 * k + (1 / th**2 - (1 + np.cos(th)) / (2 * th * np.sin(th) + 1e-300)) * k @ k
    return np.concatenate([v_inv @ t[:3, 3], phi])


def se3_inv(t):
    out = np.eye(4)
    out[:3, :3] = t[:3, :3].T
    out[:3, 3] = -t[:3, :3].T @ t[:3, 3]
    return out


def adjoint(t):
    a = np.zeros((6, 6))
    a[:3, :3] = a[3:, 3:] = t[:3, :3]
    a[:3, 3:] = skew(t[:3, 3]) @ t[:3, :3]
    return a


# ------------------------------------------------------------------- camera
@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)

    def back_project(self, uv, z):
        return np.stack([(uv[:, 0] - self.cx) / self.fx * z, (uv[:, 1] - self.cy) / self.fy * z, z], 1)

    def project(self, p):
        z = np.where(np.abs(p[..., 2]) < 1e-9, 1e-9, p[..., 2])
        return np.stack([self.fx * p[..., 0] / z + self.cx, self.fy * p[..., 1] / z + self.cy], -1)


# ----------------------------------------------------------- pose estimation
def kabsch(p, q):
    """Least-squares rigid transforms with q = R p + t. Batched: p, q are [..., N, 3]."""
    mp, mq = p.mean(-2, keepdims=True), q.mean(-2, keepdims=True)
    u, _, vt = np.linalg.svd(np.swapaxes(p - mp, -1, -2) @ (q - mq))
    d = np.sign(np.linalg.det(np.swapaxes(vt, -1, -2) @ np.swapaxes(u, -1, -2)))
    s = np.ones(d.shape + (3,))
    s[..., 2] = d
    r = np.swapaxes(vt, -1, -2) @ (s[..., None] * np.swapaxes(u, -1, -2))
    t = mq[..., 0, :] - (r @ np.swapaxes(mp, -1, -2))[..., 0]
    return r, t


def refine_pose(pose, pts, uv, cam: Camera, iters=10, huber=2.0):
    """Gauss-Newton on the Huber reprojection error of 3-D points `pts` seen at pixels `uv`."""
    for _ in range(iters):
        y = pts @ pose[:3, :3].T + pose[:3, 3]
        e = cam.project(y) - uv
        w = np.minimum(1.0, huber / np.maximum(np.linalg.norm(e, axis=1), 1e-9))
        iz = 1 / y[:, 2]
        dpi = np.zeros((len(y), 2, 3))
        dpi[:, 0, 0], dpi[:, 0, 2] = cam.fx * iz, -cam.fx * y[:, 0] * iz**2
        dpi[:, 1, 1], dpi[:, 1, 2] = cam.fy * iz, -cam.fy * y[:, 1] * iz**2
        j = np.concatenate([dpi, -dpi @ skew(y)], 2)  # left perturbation: d(exp(xi) y) = rho + phi x y
        h = np.einsum("n,nki,nkj->ij", w, j, j)
        g = np.einsum("n,nki,nk->i", w, j, e)
        step = -np.linalg.solve(h + 1e-9 * np.eye(6), g)
        pose = se3_exp(step) @ pose
        if np.linalg.norm(step) < 1e-8:
            break
    return pose


def estimate_pose(pts, pts_cur, uv_cur, cam: Camera, rng, hypotheses=256, thresh_px=3.0, min_inliers=12):
    """RANSAC (3-point Kabsch) scored by reprojection error, then nonlinear refinement on the inliers.

    pts: 3-D points in the reference frame. pts_cur: the same points from the current depth image.
    Returns (T_cur_ref, inlier mask) or (None, mask).
    """
    n = len(pts)
    if n < min_inliers:
        return None, np.zeros(n, bool)
    idx = np.argsort(rng.random((hypotheses, n)), axis=1)[:, :3]
    r, t = kabsch(pts[idx], pts_cur[idx])
    y = np.einsum("hij,nj->hni", r, pts) + t[:, None]
    err = np.linalg.norm(cam.project(y) - uv_cur, axis=-1)
    ok = (err < thresh_px) & (y[..., 2] > 0.05)
    best = int(ok.sum(1).argmax())
    inl = ok[best]
    if inl.sum() < min_inliers:
        return None, inl
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = r[best], t[best]
    for _ in range(2):  # refine, then re-select inliers with the better pose
        pose = refine_pose(pose, pts[inl], uv_cur[inl], cam)
        y = pts @ pose[:3, :3].T + pose[:3, 3]
        inl = (np.linalg.norm(cam.project(y) - uv_cur, axis=1) < thresh_px) & (y[:, 2] > 0.05)
        if inl.sum() < min_inliers:
            return None, inl
    return pose, inl
