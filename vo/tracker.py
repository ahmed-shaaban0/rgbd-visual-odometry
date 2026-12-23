"""Sparse RGB-D odometry: features -> matches -> RANSAC pose -> keyframes."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import Camera, estimate_pose, se3_inv, so3_log


@dataclass
class Config:
    feature: str = "orb"  # "orb" or "sift"
    n_features: int = 1000
    keyframes: bool = True  # False: chain every pair of consecutive frames
    kf_min_inliers: int = 100  # new keyframe when tracking gets this weak ...
    kf_max_translation: float = 0.15  # ... or after moving this far (m) ...
    kf_max_rotation: float = 0.20  # ... or turning this much (rad)
    max_depth: float = 5.0  # Kinect depth noise grows with the square of the distance
    thresh_px: float = 3.0
    seed: int = 0


@dataclass
class Frame:
    uv: np.ndarray  # undistorted pixels of keypoints with valid depth
    pts: np.ndarray  # their 3-D position in the camera frame
    desc: np.ndarray


@dataclass
class Result:
    poses: np.ndarray  # T_world_camera for every frame
    keyframes: list = field(default_factory=list)  # frame index of each keyframe
    kf_frames: list = field(default_factory=list)  # Frame of each keyframe
    ref: list = field(default_factory=list)  # for each frame, its keyframe (index into keyframes)
    inliers: list = field(default_factory=list)
    lost: int = 0


class Extractor:
    def __init__(self, cfg: Config, cam: Camera):
        self.cfg, self.cam = cfg, cam
        if cfg.feature == "orb":
            self.det = cv2.ORB_create(cfg.n_features, scaleFactor=1.2, nlevels=8, fastThreshold=10)
            self.norm, self.ratio = cv2.NORM_HAMMING, 0.80
        elif cfg.feature == "sift":
            self.det = cv2.SIFT_create(cfg.n_features)
            self.norm, self.ratio = cv2.NORM_L2, 0.75
        else:
            raise ValueError(f"unknown feature {cfg.feature!r}")
        self.matcher = cv2.BFMatcher(self.norm)
        self.k = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]])

    def __call__(self, gray, depth) -> Frame:
        kps, desc = self.det.detectAndCompute(gray, None)
        if desc is None:
            return Frame(np.zeros((0, 2)), np.zeros((0, 3)), np.zeros((0, 32), np.uint8))
        raw = np.array([k.pt for k in kps])
        ij = np.round(raw).astype(int)
        z = depth[ij[:, 1].clip(0, depth.shape[0] - 1), ij[:, 0].clip(0, depth.shape[1] - 1)]
        ok = (z > 0.3) & (z < self.cfg.max_depth)
        raw, z, desc = raw[ok], z[ok].astype(float), desc[ok]
        if len(raw) == 0:
            return Frame(np.zeros((0, 2)), np.zeros((0, 3)), desc)
        uv = cv2.undistortPoints(raw[:, None], self.k, np.array(self.cam.dist), P=self.k)[:, 0]
        return Frame(uv, self.cam.back_project(uv, z), desc)

    def match(self, a: Frame, b: Frame):
        """Ratio test plus mutual consistency. Returns index arrays into a and b."""
        if len(a.desc) < 2 or len(b.desc) < 2:
            return np.zeros(0, int), np.zeros(0, int)
        fwd = {
            m.queryIdx: m.trainIdx
            for m, n in self.matcher.knnMatch(a.desc, b.desc, k=2)
            if m.distance < self.ratio * n.distance
        }
        bwd = {m.queryIdx: m.trainIdx for (m,) in self.matcher.knnMatch(b.desc, a.desc, k=1)}
        pairs = [(i, j) for i, j in fwd.items() if bwd.get(j) == i]
        return (np.array(v, int) for v in zip(*pairs)) if pairs else (np.zeros(0, int), np.zeros(0, int))

    def relative_pose(self, ref: Frame, cur: Frame, rng):
        """T_cur_ref and its inlier count, or (None, count)."""
        i, j = self.match(ref, cur)
        pose, inl = estimate_pose(ref.pts[i], cur.pts[j], cur.uv[j], self.cam, rng, thresh_px=self.cfg.thresh_px)
        return pose, int(inl.sum())


def track(seq, cfg: Config, progress=None) -> Result:
    rng = np.random.default_rng(cfg.seed)
    ext = Extractor(cfg, seq.camera)
    res = Result(poses=np.tile(np.eye(4), (len(seq), 1, 1)))
    velocity = np.eye(4)
    prev_frame = None
    for n in range(len(seq)):
        cur = ext(*seq[n])
        if n == 0:
            res.keyframes, res.kf_frames, res.ref, res.inliers = [0], [cur], [0], [len(cur.uv)]
            prev_frame = cur
            continue
        kf_pose, kf = res.poses[res.keyframes[-1]], res.kf_frames[-1]
        t_cur_kf, inl = ext.relative_pose(kf, cur, rng)
        make_kf = not cfg.keyframes
        if t_cur_kf is not None:
            res.poses[n] = kf_pose @ se3_inv(t_cur_kf)
            make_kf |= (
                inl < cfg.kf_min_inliers
                or np.linalg.norm(t_cur_kf[:3, 3]) > cfg.kf_max_translation
                or np.linalg.norm(so3_log(t_cur_kf[:3, :3])) > cfg.kf_max_rotation
            )
        else:
            # keyframe match failed: fall back to the previous frame, then to constant velocity
            t_cur_prev, inl = ext.relative_pose(prev_frame, cur, rng)
            if t_cur_prev is not None:
                res.poses[n] = res.poses[n - 1] @ se3_inv(t_cur_prev)
            else:
                res.poses[n] = res.poses[n - 1] @ velocity
                res.lost += 1
            make_kf = True
        velocity = se3_inv(res.poses[n - 1]) @ res.poses[n]
        if make_kf:
            res.keyframes.append(n)
            res.kf_frames.append(cur)
        res.ref.append(len(res.keyframes) - 1)
        res.inliers.append(inl)
        prev_frame = cur
        if progress and n % 200 == 0:
            progress(n)
    return res
