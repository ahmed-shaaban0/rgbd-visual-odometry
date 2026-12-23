import numpy as np
import pytest

from vo.dataset import nearest, quat_to_mat
from vo.geometry import Camera, adjoint, estimate_pose, kabsch, refine_pose, se3_exp, se3_inv, se3_log
from vo.metrics import ate, rpe
from vo.posegraph import Edge, optimize

CAM = Camera(500.0, 500.0, 320.0, 240.0)
rng = np.random.default_rng(0)


def scene(n=200):
    return np.column_stack([rng.uniform(-1, 1, (n, 2)), rng.uniform(1, 4, n)])


@pytest.mark.parametrize("scale", [1e-9, 1e-3, 0.5, 2.5])
def test_exp_log_roundtrip(scale):
    for _ in range(20):
        xi = rng.normal(size=6)
        xi *= scale / np.linalg.norm(xi[3:])
        np.testing.assert_allclose(se3_log(se3_exp(xi)), xi, atol=1e-7 * max(1, scale), rtol=1e-6)


def test_rotation_by_pi():
    r = se3_exp(np.array([0, 0, 0, 0, np.pi, 0]))
    np.testing.assert_allclose(np.abs(se3_log(r)[3:]), [0, np.pi, 0], atol=1e-6)


def test_adjoint_moves_twists_across_a_pose():
    t, xi = se3_exp(rng.normal(size=6)), 0.3 * rng.normal(size=6)
    np.testing.assert_allclose(t @ se3_exp(xi), se3_exp(adjoint(t) @ xi) @ t, atol=1e-10)


def test_kabsch_recovers_transform_and_never_reflects():
    t = se3_exp(rng.normal(size=6))
    p = scene()
    r, tr = kabsch(p, p @ t[:3, :3].T + t[:3, 3])
    np.testing.assert_allclose(r, t[:3, :3], atol=1e-10)
    np.testing.assert_allclose(tr, t[:3, 3], atol=1e-10)
    r, _ = kabsch(p[:3] * [1, 1, 0], p[:3] * [-1, 1, 0])
    assert np.linalg.det(r) == pytest.approx(1)


def test_refinement_reaches_the_exact_pose():
    t = se3_exp(np.array([0.05, -0.02, 0.1, 0.02, 0.05, -0.03]))
    p = scene()
    uv = CAM.project(p @ t[:3, :3].T + t[:3, 3])
    np.testing.assert_allclose(refine_pose(np.eye(4), p, uv, CAM, iters=20), t, atol=1e-8)


def test_ransac_survives_half_outliers():
    t = se3_exp(np.array([0.1, 0.0, -0.05, 0.05, -0.1, 0.02]))
    p = scene(300)
    q = p @ t[:3, :3].T + t[:3, 3]
    uv = CAM.project(q) + rng.normal(scale=0.3, size=(300, 2))
    bad = rng.permutation(300)[:150]
    q[bad] = scene(150)
    uv[bad] = CAM.project(q[bad])
    pose, inl = estimate_pose(p, q, uv, CAM, np.random.default_rng(1))
    assert np.linalg.norm(se3_log(se3_inv(t) @ pose)) < 5e-3
    assert inl[bad].mean() < 0.1 and np.delete(inl, bad).mean() > 0.95


def test_too_few_points_is_reported_as_failure():
    pose, inl = estimate_pose(scene(5), scene(5), np.zeros((5, 2)), CAM, rng)
    assert pose is None and not inl.any()


def test_pose_graph_removes_drift():
    """A closed circle with biased odometry: one loop edge must pull the trajectory back together."""
    n = 40
    step = se3_exp(np.array([0.2, 0, 0, 0, 0, 2 * np.pi / n]))
    truth = [np.eye(4)]
    for _ in range(n - 1):
        truth.append(truth[-1] @ step)
    bias = se3_exp(np.array([0.004, 0.002, 0.001, 0, 0, 0.004]))
    drift, edges = [np.eye(4)], []
    for k in range(n - 1):
        edges.append(Edge(k, k + 1, step @ bias))
        drift.append(drift[-1] @ step @ bias)
    edges.append(Edge(0, n - 1, truth[-1], weight=100, loop=False))
    fixed, cost = optimize(drift, edges)
    assert cost[-1] < cost[0]
    assert ate(np.array(fixed), np.array(truth)) < 0.5 * ate(np.array(drift), np.array(truth))


def test_metrics_ignore_a_global_transform_and_measure_drift():
    gt = np.array([se3_exp(np.array([0.1 * k, 0.02 * k**1.5, 0, 0, 0, 0.05 * k])) for k in range(50)])
    moved = np.array([se3_exp(np.ones(6)) @ t for t in gt])
    stamps = np.arange(50) / 10
    assert ate(moved, gt) == pytest.approx(0, abs=1e-9)
    assert rpe(moved, gt, stamps)[0] == pytest.approx(0, abs=1e-9)


def test_timestamp_association():
    b = np.array([0.0, 1.0, 2.0])
    assert nearest(np.array([0.01, 0.99, 1.6, 2.5]), b, 0.05).tolist() == [0, 1, -1, -1]


def test_quaternion_identity():
    np.testing.assert_allclose(quat_to_mat([0, 0, 0, 1]), np.eye(3))
