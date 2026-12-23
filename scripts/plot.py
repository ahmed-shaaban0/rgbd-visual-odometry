"""Trajectory and error figures from results/, plus a Markdown table on stdout."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vo.metrics import align  # noqa: E402
from vo.style import BLUE, INK, ORANGE, use  # noqa: E402

plt = use()
OUT = ROOT / "assets"
NAMES = {
    "orb_f2f": "ORB, frame to frame",
    "sift_f2f": "SIFT, frame to frame",
    "orb_kf": "ORB, keyframes",
    "sift_kf": "SIFT, keyframes",
}


def trajectories(seqs, variant):
    """Top view. Panel widths follow the shape of each path, so one metre has the same length everywhere."""
    paths = [np.load(ROOT / "results" / f"traj_{s}_{variant}.npz") for s in seqs]
    span = [np.ptp(z["gt"][:, :2], axis=0) + 0.3 for z in paths]
    fig, axes = plt.subplots(
        1, len(seqs), figsize=(12, 5), layout="constrained", squeeze=False, width_ratios=[s[0] for s in span]
    )
    for ax, name, z in zip(axes[0], seqs, paths):
        gt = np.tile(np.eye(4), (len(z["gt"]), 1, 1))
        gt[:, :3, 3] = z["gt"]
        ax.plot(*z["gt"][:, :2].T, color=INK, lw=1.4, label="Motion capture")
        for key, c, lab in (("odometry", ORANGE, "Odometry only"), ("closed", BLUE, "With loop closure")):
            ax.plot(*align(z[key], gt)[:, :2, 3].T, color=c, lw=1.6, label=lab)
        ax.set(title=f"fr1/{name}", xlabel="x (m)", aspect="equal")
    axes[0, 0].set_ylabel("y (m)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, loc="outside lower center")
    fig.savefig(OUT / "trajectories.png")


def error_over_time(seq, variant):
    z = np.load(ROOT / "results" / f"traj_{seq}_{variant}.npz")
    gt = np.tile(np.eye(4), (len(z["gt"]), 1, 1))
    gt[:, :3, 3] = z["gt"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    t = z["stamps"] - z["stamps"][0]
    for key, c, lab in (("odometry", ORANGE, "Odometry only"), ("closed", BLUE, "With loop closure")):
        ax.plot(t, 100 * np.linalg.norm(align(z[key], gt)[:, :3, 3] - z["gt"], axis=1), color=c, label=lab)
    ax.set(xlabel="Time (s)", ylabel="Position error (cm)", title=f"Drift on fr1/{seq}", ylim=(0, None))
    ax.legend()
    fig.savefig(OUT / "error_over_time.png")


def table(runs, seqs):
    print(
        "| Sequence | Variant | ATE odometry (cm) | ATE with loops (cm) | Drift (cm/s) | Drift (°/s) |\n"
        "|---|---|---|---|---|---|"
    )
    for s in seqs:
        for v, name in NAMES.items():
            r = [x for x in runs if (x["sequence"], x["variant"]) == (s, v)]
            if not r:
                continue
            f = lambda k, sub, m=1, r=r: np.array([m * x[k][sub] for x in r])  # noqa: E731
            pm = lambda a: f"{a.mean():.1f} ± {a.std(ddof=1):.1f}"  # noqa: E731
            print(
                f"| {s} | {name} | {pm(f('odometry', 'ate_m', 100))} | "
                + (pm(f("closed", "ate_m", 100)) if "closed" in r[0] else "–")
                + f" | {f('odometry', 'rpe_m_per_s', 100).mean():.1f} | {f('odometry', 'rpe_deg_per_s').mean():.1f}"
                + " |"
            )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    runs = [json.loads(p.read_text()) for p in sorted((ROOT / "results").glob("*_s?.json"))]
    seqs = [s for s in ("xyz", "desk", "room") if any(r["sequence"] == s for r in runs)]
    best = sys.argv[1] if len(sys.argv) > 1 else "sift_kf"
    trajectories(seqs, best)
    error_over_time(seqs[-1], best)
    table(runs, seqs)
