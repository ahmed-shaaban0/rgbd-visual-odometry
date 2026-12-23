"""TUM RGB-D benchmark reader (Sturm et al., 2012)."""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from .geometry import Camera

URL = "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_{}.tgz"
FR1 = Camera(517.3, 516.5, 318.6, 255.3, (0.2624, -0.9531, -0.0054, 0.0026, 1.1633))
DEPTH_SCALE = 5000.0


def download(root: Path, name: str) -> Path:
    folder = root / f"rgbd_dataset_freiburg1_{name}"
    if not folder.exists():
        root.mkdir(parents=True, exist_ok=True)
        archive = root / f"{name}.tgz"
        if not archive.exists():
            urllib.request.urlretrieve(URL.format(name), archive)
        with tarfile.open(archive) as f:
            f.extractall(root, filter="data")
    return folder


def _read_list(path: Path):
    rows = [ln.split() for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    return np.array([float(r[0]) for r in rows]), [r[1:] for r in rows]


def nearest(a, b, tol):
    """For each stamp in a, index of the nearest stamp in sorted b, or -1 if it is further than tol."""
    j = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
    j = np.where(np.abs(a - b[j - 1]) < np.abs(a - b[j]), j - 1, j)
    return np.where(np.abs(a - b[j]) <= tol, j, -1)


def quat_to_mat(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class TumSequence:
    """Frames where colour, depth and motion-capture ground truth all exist within 20 ms."""

    def __init__(self, folder: Path, camera: Camera = FR1):
        self.folder, self.camera = Path(folder), camera
        t_rgb, rgb = _read_list(self.folder / "rgb.txt")
        t_d, depth = _read_list(self.folder / "depth.txt")
        t_gt, gt = _read_list(self.folder / "groundtruth.txt")
        jd, jg = nearest(t_rgb, t_d, 0.02), nearest(t_rgb, t_gt, 0.02)
        keep = np.flatnonzero((jd >= 0) & (jg >= 0))
        self.stamps = t_rgb[keep]
        self.rgb = [self.folder / rgb[i][0] for i in keep]
        self.depth = [self.folder / depth[jd[i]][0] for i in keep]
        self.gt = np.tile(np.eye(4), (len(keep), 1, 1))
        for k, i in enumerate(keep):
            v = [float(x) for x in gt[jg[i]]]
            self.gt[k, :3, :3], self.gt[k, :3, 3] = quat_to_mat(v[3:7]), v[:3]

    def __len__(self):
        return len(self.stamps)

    def __getitem__(self, i):
        import cv2

        # imdecode instead of imread: OpenCV on Windows cannot open non-ASCII paths
        gray = cv2.imdecode(np.fromfile(self.rgb[i], np.uint8), cv2.IMREAD_GRAYSCALE)
        depth = cv2.imdecode(np.fromfile(self.depth[i], np.uint8), cv2.IMREAD_UNCHANGED)
        return gray, depth.astype(np.float32) / DEPTH_SCALE

    def color(self, i):
        import cv2

        return cv2.imdecode(np.fromfile(self.rgb[i], np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
