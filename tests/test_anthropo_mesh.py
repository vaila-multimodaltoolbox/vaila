"""Tests of vaila/anthropo_mesh.py with a fake SAM 3D Body estimator (no weights)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from vaila import anthropo_geometry as geo
from vaila import anthropo_mesh as amesh

torch = pytest.importorskip("torch")


def _keypoints(scale=1.0):
    k = np.zeros((70, 3))
    k[geo.MHR["left_hip"]] = (0.1, 0.9, 0)
    k[geo.MHR["right_hip"]] = (-0.1, 0.9, 0)
    k[geo.MHR["left_shoulder"]] = (0.18, 1.45, 0)
    k[geo.MHR["right_shoulder"]] = (-0.18, 1.45, 0)
    k[geo.MHR["left_ankle"]] = (0.1, 0.1, 0)
    return k * scale


class FakeHead(torch.nn.Module):
    """MHR-like forward: a box whose height is 1.6 m neutral, 1.7 m * (1 + shape[0]) standing."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.calls = []

    def mhr_forward(self, **kw):
        self.calls.append(kw)
        standing = bool(torch.any(kw["body_pose_params"] != 0))
        k = 1.0 + float(kw["shape_params"][0, 0])
        height = (1.7 if standing else 1.6) * k
        verts = np.array(
            [[x, y, z] for x in (-0.2, 0.2) for y in (0.05, 0.05 + height) for z in (-0.1, 0.1)]
        )
        kps = _keypoints(height / 1.6)
        return (
            torch.tensor(verts[None], dtype=torch.float32),
            torch.tensor(kps[None], dtype=torch.float32),
        )


class FakeEstimator:
    def __init__(self):
        self.model = SimpleNamespace(head_pose=FakeHead())
        self.faces = np.array([[0, 1, 2]])


def _fit(view, shape0=0.0, iou=0.85, yaw_err=2.0, pose=1.0):
    shape = np.zeros(amesh.N_SHAPE)
    shape[0] = shape0
    return amesh.ViewMeshFit(
        view=view,
        shape=shape,
        scale=np.zeros(amesh.N_SCALE),
        body_pose=np.full(amesh.N_BODY_POSE, pose),
        hand_pose=np.zeros(amesh.N_HAND_POSE),
        vertices_cam=np.zeros((4, 3)),
        keypoints_2d=np.zeros((70, 2)),
        keypoints_3d_cam=np.zeros((70, 3)),
        focal_px=1000.0,
        iou=iou,
        yaw_error_deg=yaw_err,
    )


def test_fit_from_output_adds_the_camera_translation():
    out = {
        "pred_cam_t": np.array([0.0, 1.0, 3.0]),
        "pred_vertices": np.zeros((5, 3)),
        "pred_keypoints_3d": np.zeros((70, 3)),
        "pred_keypoints_2d": np.zeros((70, 2)),
        "shape_params": np.arange(45.0),
        "scale_params": np.arange(28.0),
        "body_pose_params": np.zeros(133),
        "hand_pose_params": np.zeros(108),
        "focal_length": np.array([1234.0]),
    }
    fit = amesh.fit_from_output("frontal", out)
    assert fit.vertices_cam[0].tolist() == [0.0, 1.0, 3.0]
    assert fit.focal_px == 1234.0 and fit.shape.shape == (45,)


def test_body_yaw_convention():
    k = np.zeros((70, 3))
    k[geo.MHR["left_hip"]] = (0.1, 0, 3)
    k[geo.MHR["right_hip"]] = (-0.1, 0, 3)
    k[geo.MHR["left_shoulder"]] = (0.2, -0.5, 3)
    k[geo.MHR["right_shoulder"]] = (-0.2, -0.5, 3)
    assert amesh.body_yaw_deg(k) == pytest.approx(0.0)
    back = k.copy()
    back[:, 0] *= -1
    assert abs(amesh.body_yaw_deg(back)) == pytest.approx(180.0)
    side = np.zeros((70, 3))
    side[geo.MHR["left_hip"]] = (0, 0, 2.9)  # left side nearer the camera
    side[geo.MHR["right_hip"]] = (0, 0, 3.1)
    assert amesh.body_yaw_deg(side) == pytest.approx(-90.0)


def test_select_and_fuse_views():
    fits = [
        _fit("frontal", 0.10, iou=0.9, yaw_err=0.0),
        _fit("lateral_left", 0.20, iou=0.8, yaw_err=60.0),
        _fit("posterior", 0.30, iou=0.5, yaw_err=1.0),
        _fit("lateral_right", 0.40, iou=0.8, yaw_err=10.0),
    ]
    amesh.select_views(fits)
    assert [f.used for f in fits] == [True, False, False, True]
    assert fits[3].weight == pytest.approx(0.8 * math.cos(math.radians(10)))
    fused = amesh.fuse_fits(fits)
    w0, w3 = 0.9, 0.8 * math.cos(math.radians(10))
    assert fused.shape[0] == pytest.approx((0.1 * w0 + 0.4 * w3) / (w0 + w3))
    assert set(fused.weights) == {"frontal", "lateral_right"}
    with pytest.raises(RuntimeError):
        amesh.fuse_fits([_fit("frontal", iou=0.1)])


def test_body_mesh_is_scaled_to_the_real_height():
    est = FakeEstimator()
    fits = amesh.select_views([_fit("frontal", 0.0), _fit("posterior", 0.0)])
    fused = amesh.fuse_fits(fits)
    body = amesh.build_body_mesh(est, fused, fits, height_cm=187.0)
    assert body.native_stature_cm == pytest.approx(170.0, rel=1e-5)
    assert body.scale_factor == pytest.approx(187.0 / 170.0, rel=1e-5)
    assert np.ptp(body.standing_vertices_cm[:, 1]) == pytest.approx(187.0, rel=1e-5)
    assert body.standing_vertices_cm[:, 1].min() == pytest.approx(0.0, abs=1e-6)
    # Neutral pose keeps its own (shorter) height, at the same metric factor.
    assert np.ptp(body.neutral_vertices_cm[:, 1]) == pytest.approx(160.0 * 187.0 / 170.0, rel=1e-5)
    assert set(body.posed_kps_cm) == {"frontal", "posterior"}
    assert body.standing_view == "frontal"
    per_view = amesh.per_view_bodies(est, fits, 187.0)
    assert np.ptp(per_view["posterior"][2][:, 1]) == pytest.approx(187.0, rel=1e-5)


def test_rasterize_and_iou_of_a_projected_square():
    # Two triangles forming a 1 m square at 2 m depth, focal 400 px -> 200 px square.
    V = np.array([[-0.5, -0.5, 2.0], [0.5, -0.5, 2.0], [0.5, 0.5, 2.0], [-0.5, 0.5, 2.0]])
    F = np.array([[0, 1, 2], [0, 2, 3]])
    sil = amesh.rasterize(V, F, 400.0, (400, 400), scale=1.0)
    assert abs(int(sil.sum()) - 200 * 200) < 900
    mask = np.zeros((400, 400), bool)
    mask[100:300, 100:300] = True
    fit = _fit("frontal")
    fit.vertices_cam = V
    fit.focal_px = 400.0
    assert amesh.mesh_iou(fit, F, mask, scale=1.0) > 0.97


def test_obj_round_trip(tmp_path):
    V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    F = np.array([[0, 1, 2]])
    path = tmp_path / "m.obj"
    amesh.write_obj(path, V, F)
    V2, F2 = amesh.read_obj(path)
    assert np.allclose(V, V2) and np.array_equal(F, F2)


def test_box_from_mask_is_padded_and_clipped():
    m = np.zeros((100, 50), bool)
    m[10:90, 5:49] = True
    box = amesh.box_from_mask(m)
    pad = 0.05 * 79
    assert box[0] == pytest.approx(5 - pad) and box[1] == pytest.approx(10 - pad)
    assert box[2] == 49.0  # clipped to the image
    assert box[3] == pytest.approx(89 + pad)


# ---------------------------------------------------------------------------
# Placement, colours, texture, silhouette refinement
# ---------------------------------------------------------------------------

FLIP = np.diag([1.0, -1.0, -1.0])  # body (y up, facing +z) -> camera (y down, looking +z)


def _box(width, height=1.6, depth=0.3):
    V = np.array(
        [
            [x, y, z]
            for x in (-width / 2, width / 2)
            for y in (0.0, height)
            for z in (-depth / 2, depth / 2)
        ]
    )
    F = np.array(
        [
            [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
            [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
        ]
    )  # fmt: skip
    return V, F


def test_rigid_placement_recovers_the_camera():
    V, _F = _box(0.4)
    t = np.array([0.1, 0.8, 3.0])
    R, t2, rms = amesh.rigid_placement(V, V @ FLIP.T + t)
    assert np.allclose(R, FLIP, atol=1e-9) and np.allclose(t2, t) and rms < 1e-9


def _sphere(r=0.3, n_lat=16, n_lon=32):
    V = [[0, r, 0]]
    for i in range(1, n_lat):
        phi = np.pi * i / n_lat
        for j in range(n_lon):
            th = 2 * np.pi * j / n_lon
            V.append([r * np.sin(phi) * np.cos(th), r * np.cos(phi), r * np.sin(phi) * np.sin(th)])
    V.append([0, -r, 0])
    V = np.asarray(V)
    south = len(V) - 1

    def idx(i, j):
        return 1 + (i - 1) * n_lon + (j % n_lon)

    F = [[0, idx(1, j + 1), idx(1, j)] for j in range(n_lon)]
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            F += [
                [idx(i, j), idx(i, j + 1), idx(i + 1, j)],
                [idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)],
            ]
    F += [[south, idx(n_lat - 1, j), idx(n_lat - 1, j + 1)] for j in range(n_lon)]
    return V, np.asarray(F)


class GradHead(torch.nn.Module):
    """Differentiable stand-in for MHR: an ellipsoid 0.4 m x (1 + shape[0]) wide, 1.6 m tall."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        V, _F = _sphere(1.0, 24, 48)
        self.base = torch.tensor(V, dtype=torch.float32)

    def mhr_forward(self, **kw):
        s = kw["shape_params"][0, 0]
        k = torch.stack([0.2 * (1.0 + s), torch.tensor(0.8), torch.tensor(0.15)])
        V = self.base * k
        K = torch.zeros(70, 3)
        return V[None], K[None]


class GradEstimator:
    def __init__(self):
        self.model = SimpleNamespace(head_pose=GradHead())
        self.faces = _sphere(1.0, 24, 48)[1]


def _box_target(est, true_width):
    """A frontal photo of a body ``true_width`` wide, fitted by a 0.4 m wide one."""
    t = np.array([0.0, 0.0, 3.0])
    fit = _fit("frontal", 0.0)
    own, _k = amesh.mhr_mesh(est, fit.shape, fit.scale, fit.body_pose, fit.hand_pose)
    fit.vertices_cam = own @ FLIP.T + t
    fit.focal_px = 2400.0
    true = own * np.array([true_width / 0.4, 1.0, 1.0])
    mask = amesh.rasterize(true @ FLIP.T + t, est.faces, 2400.0, (1500, 1000), 1.0)
    return amesh.SilhouetteTarget(fit, mask, top_row=-1.0, bottom_row=1e9)


def test_refinement_follows_a_slightly_wider_silhouette():
    est = GradEstimator()
    tg = _box_target(est, 0.412)  # 3 % wider: a real body, tight clothes
    fused = amesh.FusedParams(np.zeros(amesh.N_SHAPE), np.zeros(amesh.N_SCALE), {"frontal": 1.0})
    new, info = amesh.refine_to_silhouettes(est, [tg], fused, iterations=150)
    assert info["accepted"], info
    assert info["mean_iou_after"] > info["mean_iou_before"]
    assert 0.01 < new.shape[0] < 0.05
    assert abs(info["volume_change_pct"]) <= 100 * amesh.REFINE_MAX_VOLUME_CHANGE


def test_refinement_that_fills_loose_clothes_is_rejected():
    est = GradEstimator()
    tg = _box_target(est, 0.56)  # 40 % wider: clothing, not body
    fused = amesh.FusedParams(np.zeros(amesh.N_SHAPE), np.zeros(amesh.N_SCALE), {"frontal": 1.0})
    new, info = amesh.refine_to_silhouettes(est, [tg], fused, iterations=150)
    assert not info["accepted"]
    assert "volume" in info["reason"] and info["volume_change_pct"] > 5
    assert np.array_equal(new.shape, fused.shape)  # the fused body is kept


def test_vertex_colors_and_texture_from_a_photo():
    V, F = _sphere()
    t = np.array([0.0, 0.0, 3.0])
    fit = _fit("frontal")
    fit.vertices_cam = V @ FLIP.T + t
    fit.focal_px = 2000.0
    h, w = 800, 800
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2] = (0, 0, 255)  # BGR red on the image left (the body's right)
    img[:, w // 2 :] = (255, 0, 0)  # blue on the image right (the body's left)
    mask = amesh.rasterize(fit.vertices_cam, F, 2000.0, (h, w), 1.0)
    colors, seen = amesh.vertex_colors([fit], {"frontal": img}, {"frontal": mask}, F, erode_px=1)
    facing = V[:, 2] > 0.2  # well inside the visible half
    hidden = V[:, 2] < -0.05
    assert seen[facing].all() and not seen[hidden].any()
    left = facing & (V[:, 0] > 0.05)
    assert (colors[left, 2] > 200).all() and (colors[left, 0] < 60).all()  # blue
    right = facing & (V[:, 0] < -0.05)
    assert (colors[right, 0] > 200).all()  # red
    assert colors.shape == (len(V), 3)  # unseen back vertices filled from neighbours
    T = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    TF = np.tile([[0, 1, 2]], (len(F), 1))
    tex, coverage = amesh.bake_texture(
        [fit], {"frontal": img}, {"frontal": mask}, F, T, TF, size=32, erode_px=1
    )
    assert tex.shape == (32, 32, 3) and 0.0 <= coverage <= 1.0


def test_textured_obj_round_trip(tmp_path):
    V, F = _box(0.4)
    T = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    TF = np.tile([[0, 1, 3]], (len(F), 1))
    path = tmp_path / "subject.obj"
    amesh.write_textured_obj(path, V, F, T, TF, "tex.jpg")
    assert "map_Kd tex.jpg" in (tmp_path / "subject.mtl").read_text()
    V2, F2, T2, TF2 = amesh.read_obj_uv(path)
    assert (
        np.allclose(V, V2)
        and np.array_equal(F, F2)
        and np.allclose(T, T2)
        and np.array_equal(TF, TF2)
    )
    C = np.full((len(V), 3), 200, np.uint8)
    amesh.write_obj(tmp_path / "c.obj", V, F, C)
    _V, _F, C2 = amesh.read_obj_colors(tmp_path / "c.obj")
    assert C2 is not None and np.array_equal(C, C2)
