# RGB-D Visual Odometry with Loop Closure

[![tests](https://github.com/ahmed-shaaban0/rgbd-visual-odometry/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmed-shaaban0/rgbd-visual-odometry/actions/workflows/tests.yml)

*Self-study project, December 2026. The code was written with an AI coding assistant.*

Where is the camera? This project recovers the full 6-DoF path of a hand-held depth camera from its images alone, and measures the error against motion capture.

OpenCV only detects and matches features. The rest is written in NumPy and SciPy: SE(3) maths, RANSAC, Gauss-Newton pose refinement, keyframes, and a sparse pose-graph optimiser.

![Estimated and true camera paths](assets/trajectories.png)

## Results

Absolute trajectory error (ATE) on the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), mean ± standard deviation over 3 RANSAC seeds. The camera was never lost.

| Variant | fr1/xyz (8 m) | fr1/desk (9 m) | fr1/room (16 m) |
|---|---|---|---|
| ORB, frame to frame | 5.3 ± 0.4 cm | 9.4 ± 0.8 cm | 37.9 ± 0.9 cm |
| SIFT, frame to frame | 4.8 ± 0.1 cm | 8.2 ± 0.1 cm | 22.8 ± 0.7 cm |
| ORB, keyframes | 3.9 ± 0.8 cm | 8.5 ± 0.1 cm | 31.4 ± 6.4 cm |
| SIFT, keyframes | 4.4 ± 1.2 cm | 7.0 ± 1.5 cm | 15.6 ± 1.8 cm |
| ORB, keyframes + loop closure | 1.6 ± 0.1 cm | 3.3 ± 0.5 cm | 12.8 ± 1.2 cm |
| **SIFT, keyframes + loop closure** | **1.1 ± 0.0 cm** | **2.1 ± 0.2 cm** | **6.3 ± 0.2 cm** |
| *ORB-SLAM2, as published* | | *1.6 cm* | *4.7 cm* |

- **Loop closure is the biggest win.** It removes 58 to 74 % of the error, and it makes the result far less sensitive to RANSAC luck.
- **SIFT beats ORB everywhere once loops are closed.** The gap is widest in the largest scene, by a factor of two. The price is a slightly lower frame rate.
- **Keyframes help less than expected on their own.** With ORB on fr1/desk the gain is within one or two standard deviations.
- **ORB-SLAM2 stays ahead,** as it should: it also optimises the 3-D points (bundle adjustment), which this project does not.

![Position error over time](assets/error_over_time.png)

## How it works

1. **Features.** Up to 1,000 ORB or SIFT keypoints with valid depth, undistorted and lifted to 3-D.
2. **Matching.** Ratio test plus mutual consistency.
3. **Pose.** RANSAC with 256 three-point hypotheses evaluated in one batch, then Gauss-Newton on the Huber reprojection error.
4. **Keyframes.** Each frame is matched to the last keyframe, not the last frame, so standing still adds no drift.
5. **Loop closure.** A keyframe is compared with older ones that the *estimated* path places nearby. A loop counts only with at least 40 geometric inliers.
6. **Pose graph.** Sparse Gauss-Newton on SE(3) with a robust kernel on loop edges.

Ground truth is used for scoring only, never for finding loops.

| File | Content |
|---|---|
| [`vo/geometry.py`](vo/geometry.py) | SE(3) exponential and logarithm, camera model, RANSAC, pose refinement |
| [`vo/tracker.py`](vo/tracker.py) | Features, matching, keyframe tracking |
| [`vo/posegraph.py`](vo/posegraph.py) | Loop search and pose-graph optimisation |
| [`vo/metrics.py`](vo/metrics.py) | ATE and relative pose error |
| [`tests/`](tests/test_vo.py) | Synthetic scenes with known motion, half the matches wrong, and a drifting loop |

## Run it

```bash
pip install -r requirements.txt
pytest
python scripts/run.py --seq desk --variants sift_kf    # downloads 350 MB
python scripts/run.py --seq xyz desk room --workers 4  # everything, 1.6 GB
python scripts/plot.py                                 # figures and results table
```

## Limitations

- About 4 to 5 frames per second on one laptop CPU core, so not real time.
- Loops are proposed from the estimated position. If drift exceeds the 1.5 m search radius, the loop is missed. A place-recognition model would fix this.
- All three sequences are indoor and static. Moving people or blank walls would break the matching.

## References

Sturm et al., *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012 · Mur-Artal and Tardós, *ORB-SLAM2*, IEEE T-RO 2017 · Kümmerle et al., *g2o: A General Framework for Graph Optimization*, ICRA 2011

Dataset: TUM RGB-D, CC BY 4.0.
