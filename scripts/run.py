"""Run odometry variants on TUM RGB-D sequences and score them against motion capture.

python scripts/run.py --data data --seq desk xyz room --workers 4
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vo.dataset import TumSequence, download  # noqa: E402
from vo.metrics import ate, path_length, rpe  # noqa: E402
from vo.posegraph import close_loops  # noqa: E402
from vo.tracker import Config, Extractor, track  # noqa: E402

VARIANTS = {
    "orb_f2f": Config(feature="orb", keyframes=False),
    "sift_f2f": Config(feature="sift", keyframes=False),
    "orb_kf": Config(feature="orb"),
    "sift_kf": Config(feature="sift"),
}


def score(poses, seq):
    t, r = rpe(poses, seq.gt, seq.stamps)
    return dict(ate_m=ate(poses, seq.gt), rpe_m_per_s=t, rpe_deg_per_s=r)


def result_path(name, variant, seed):
    return ROOT / "results" / f"{name}_{variant}_s{seed}.json"


def run(job):
    import cv2

    cv2.setNumThreads(1)
    folder, name, variant, seed = job
    seq = TumSequence(folder)
    cfg = Config(**{**asdict(VARIANTS[variant]), "seed": seed})
    t0 = time.perf_counter()
    res = track(seq, cfg)
    dt = time.perf_counter() - t0
    out = dict(
        sequence=name,
        variant=variant,
        seed=seed,
        frames=len(seq),
        path_m=path_length(seq.gt),
        fps=len(seq) / dt,
        keyframes=len(res.keyframes),
        lost=res.lost,
        median_inliers=float(np.median(res.inliers)),
        odometry=score(res.poses, seq),
    )
    traj = dict(gt=seq.gt[:, :3, 3], stamps=seq.stamps, odometry=res.poses)
    if cfg.keyframes:
        t0 = time.perf_counter()
        closed, loops = close_loops(res, Extractor(cfg, seq.camera), seed)
        out.update(loops=len(loops), loop_seconds=time.perf_counter() - t0, closed=score(closed, seq))
        traj.update(closed=closed, loops=np.array([(res.keyframes[e.i], res.keyframes[e.j]) for e in loops]))
    if seed == 0:
        np.savez_compressed(ROOT / "results" / f"traj_{name}_{variant}.npz", **traj)
    result_path(name, variant, seed).write_text(json.dumps(out, indent=1))  # saved at once, so a crash costs one run
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--seq", nargs="+", default=["xyz", "desk", "room"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--seeds", type=int, default=3, help="RANSAC seeds")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="repeat runs that already have a result")
    args = ap.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    folders = {s: download(args.data, s) for s in args.seq}
    todo = [(s, v, k) for s in args.seq for v in args.variants for k in range(args.seeds)]
    jobs = [(folders[s], s, v, k) for s, v, k in todo if args.force or not result_path(s, v, k).exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for future in as_completed([pool.submit(run, j) for j in jobs]):
            r = future.result()
            c = r.get("closed")
            print(
                f"{r['sequence']:<5} {r['variant']:<9} s{r['seed']} ATE {100 * r['odometry']['ate_m']:6.2f} cm"
                + (f" -> {100 * c['ate_m']:6.2f} cm with {r['loops']} loops" if c else " " * 28)
                + f"  RPE {100 * r['odometry']['rpe_m_per_s']:.2f} cm/s  {r['fps']:.1f} fps  lost {r['lost']}",
                flush=True,
            )
