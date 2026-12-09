"""Tests of vaila/anthropo_geometry.py on synthetic meshes and masks (no models)."""

import math

import numpy as np
import pytest

from vaila import anthropo_geometry as geo

# ---------------------------------------------------------------------------
# Synthetic meshes
# ---------------------------------------------------------------------------


def elliptic_cylinder(a, b, y0, y1, n=256, center=(0.0, 0.0)):
    """Closed elliptic cylinder along +Y (caps included), consistently oriented."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = center[0] + a * np.cos(t)
    z = center[1] + b * np.sin(t)
    bottom = np.stack([x, np.full(n, y0), z], 1)
    top = np.stack([x, np.full(n, y1), z], 1)
    V = np.vstack([bottom, top, [[center[0], y0, center[1]], [center[0], y1, center[1]]]])
    cb, ct = 2 * n, 2 * n + 1
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, n + i, j], [j, n + i, n + j]]
        F += [[cb, i, j], [ct, n + j, n + i]]
    return V, np.asarray(F)


def uv_sphere(rx, ry, rz, n_lat=96, n_lon=192):
    V = [[0, ry, 0]]
    for i in range(1, n_lat):
        phi = np.pi * i / n_lat
        for j in range(n_lon):
            th = 2 * np.pi * j / n_lon
            V.append(
                [rx * np.sin(phi) * np.cos(th), ry * np.cos(phi), rz * np.sin(phi) * np.sin(th)]
            )
    V.append([0, -ry, 0])
    V = np.asarray(V)
    F = []
    south = len(V) - 1

    def idx(i, j):
        return 1 + (i - 1) * n_lon + (j % n_lon)

    for j in range(n_lon):
        F.append([0, idx(1, j + 1), idx(1, j)])
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            F.append([idx(i, j), idx(i, j + 1), idx(i + 1, j)])
            F.append([idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)])
    for j in range(n_lon):
        F.append([south, idx(n_lat - 1, j), idx(n_lat - 1, j + 1)])
    return V, np.asarray(F)


def box(sx, sy, sz):
    V = np.array([[x, y, z] for x in (0, sx) for y in (0, sy) for z in (0, sz)], dtype=float)
    F = np.array(
        [
            [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
            [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
        ]
    )  # fmt: skip
    return V, F


def merge(*meshes):
    Vs, Fs, off = [], [], 0
    for V, F in meshes:
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    return np.vstack(Vs), np.vstack(Fs)


# ---------------------------------------------------------------------------
# Cross-section models
# ---------------------------------------------------------------------------


def test_ellipse_and_superellipse_perimeters():
    assert geo.ellipse_perimeter(10, 10) == pytest.approx(2 * math.pi * 10)
    assert geo.ellipse_perimeter(5, 3) == pytest.approx(25.52699, rel=1e-5)
    assert geo.superellipse_perimeter(5, 3, 2.0) == pytest.approx(
        geo.ellipse_perimeter(5, 3), rel=1e-4
    )
    # A large exponent tends to the rectangle 2a x 2b.
    assert geo.superellipse_perimeter(5, 3, 80.0) == pytest.approx(4 * (5 + 3), rel=0.02)
    assert geo.ellipse_perimeter(0, 3) == 0.0


def test_superellipse_exponent_is_recovered_from_a_scaled_relief():
    u = np.linspace(-0.85, 0.85, 120)
    for n0 in (1.8, 2.0, 2.6):
        relief = 0.37 * geo._relief_model(u, n0)  # any depth scale
        assert geo.fit_superellipse_exponent(u, relief) == pytest.approx(n0, abs=0.05)
    assert geo.fit_superellipse_exponent(u, np.zeros_like(u)) is None


# ---------------------------------------------------------------------------
# Mesh primitives
# ---------------------------------------------------------------------------


def test_slice_of_a_cylinder_is_one_closed_loop_with_the_polygon_perimeter():
    n = 128
    V, F = elliptic_cylinder(10, 10, 0, 50, n=n)
    loops = geo.slice_mesh(V, F, (0, 25, 0), (0, 1, 0))
    assert len(loops) == 1
    pts = loops[0][:, [0, 2]]
    expected = 2 * n * 10 * math.sin(math.pi / n)
    assert geo.polygon_perimeter(pts) == pytest.approx(expected, rel=1e-9)
    assert geo.convex_perimeter(pts) == pytest.approx(expected, rel=1e-9)


def test_horizontal_slice_of_an_ellipsoid_matches_the_ellipse():
    V, F = uv_sphere(15, 30, 8)
    loops = geo.slice_mesh(V, F, (0, 0.3, 0), (0, 1, 0))
    assert len(loops) == 1
    scale = math.sqrt(1 - (0.3 / 30) ** 2)
    assert geo.convex_perimeter(loops[0][:, [0, 2]]) == pytest.approx(
        geo.ellipse_perimeter(15 * scale, 8 * scale), rel=0.005
    )


def test_oblique_limb_section_gives_the_circle():
    V, F = elliptic_cylinder(4, 4, 0, 40, n=128)
    # Tilt the limb 30 degrees about Z.
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    Vt = V @ R.T
    p, q = R @ np.array([0, 0, 0.0]), R @ np.array([0, 40, 0.0])
    sec = geo.limb_section(Vt, F, p, q, 0.5)
    assert sec is not None
    assert sec.value_cm == pytest.approx(2 * math.pi * 4, rel=0.005)
    assert sec.width_cm == pytest.approx(8, rel=0.01)
    assert sec.depth_cm == pytest.approx(8, rel=0.01)


def test_volume_area_and_closedness():
    V, F = box(2, 3, 4)
    assert geo.mesh_volume(V, F) == pytest.approx(24.0)
    assert geo.mesh_area(V, F) == pytest.approx(2 * (6 + 8 + 12))
    assert geo.is_closed_manifold(F)
    assert not geo.is_closed_manifold(F[:-1])
    Vs, Fs = uv_sphere(10, 10, 10)
    assert geo.mesh_volume(Vs, Fs) == pytest.approx(4 / 3 * math.pi * 1000, rel=0.01)


def _toy_keypoints():
    K = np.zeros((70, 3))
    pts = {
        "left_shoulder": (15, 145, 0),
        "right_shoulder": (-15, 145, 0),
        "left_hip": (8, 90, 0),
        "right_hip": (-8, 90, 0),
        "left_elbow": (25, 120, 0),
        "right_elbow": (-25, 120, 0),
        "left_wrist": (25, 100, 0),
        "right_wrist": (-25, 100, 0),
        "left_middle_tip": (25, 95, 0),
        "right_middle_tip": (-25, 95, 0),
        "left_knee": (8, 50, 0),
        "right_knee": (-8, 50, 0),
        "left_ankle": (8, 8, 0),
        "right_ankle": (-8, 8, 0),
    }
    for name, xyz in pts.items():
        K[geo.MHR[name]] = xyz
    return K


def test_trunk_section_drops_the_arm_loops():
    torso = elliptic_cylinder(15, 10, 80, 150, n=256)
    arm_l = elliptic_cylinder(4, 4, 95, 145, n=64, center=(25, 0))
    arm_r = elliptic_cylinder(4, 4, 95, 145, n=64, center=(-25, 0))
    V, F = merge(torso, arm_l, arm_r)
    sec = geo.trunk_section(V, F, _toy_keypoints(), 120.0)
    assert sec is not None
    assert "arm_loop_excluded" in sec.flags
    assert sec.value_cm == pytest.approx(geo.ellipse_perimeter(15, 10), rel=0.002)
    assert sec.width_cm == pytest.approx(30, rel=0.002)
    assert sec.depth_cm == pytest.approx(20, rel=0.002)
    # Anisotropic correction of the tape polygon.
    assert sec.hull is not None
    assert geo.corrected_perimeter(sec.hull, 1.0, 1.0) == pytest.approx(sec.value_cm)
    assert geo.corrected_perimeter(sec.hull, 2.0, 2.0) == pytest.approx(2 * sec.value_cm)


def test_level_of_a_trunk_fraction():
    frame = geo.trunk_frame(_toy_keypoints())
    assert frame["trunk_cm"] == pytest.approx(55)
    assert geo.level_y(frame, 0.0) == pytest.approx(145)
    assert geo.level_y(frame, 1.0) == pytest.approx(90)


# ---------------------------------------------------------------------------
# Silhouettes
# ---------------------------------------------------------------------------


def test_row_runs_and_run_containing():
    row = np.zeros(20, bool)
    row[2:5] = True
    row[8:15] = True
    runs = geo.row_runs(row)
    assert runs == [(2, 5), (8, 15)]
    assert geo.run_containing(runs, 10) == (8, 15)
    assert geo.run_containing(runs, 6) == (2, 5)  # within the 3 px tolerance
    assert geo.run_containing([(2, 5), (14, 18)], 9) is None


def _trunk_mask(gap):
    m = np.zeros((50, 300), bool)
    m[:, 100:200] = True  # trunk
    m[:, 100 - gap - 30 : 100 - gap] = True  # left arm, 30 px wide
    m[:, 200 + gap : 200 + gap + 30] = True  # right arm
    return m


def test_trunk_extent_with_separate_and_touching_arms():
    sep = geo.trunk_extent(_trunk_mask(10), 25, 150, arm_x=[75, 225])
    assert sep.width_px == 100 and sep.flags == []
    touching = _trunk_mask(0)
    plain = geo.trunk_extent(touching, 25, 150, arm_x=[85, 215])
    assert plain.width_px == 160 and "arms_touching_trunk" in plain.flags
    arms = np.zeros_like(touching)
    arms[:, 70:100] = True
    arms[:, 200:230] = True
    cleaned = geo.trunk_extent(touching, 25, 150, exclude=arms, arm_x=[85, 215])
    assert cleaned.width_px == 100 and "arms_touching_trunk" in cleaned.flags


def test_limb_extent_refuses_merged_legs():
    m = np.zeros((20, 200), bool)
    m[:, 40:70] = True
    m[:, 100:130] = True
    one = geo.limb_extent(m, 10, 55, other_x=[115])
    assert one.width_px == 30
    m[:, 70:100] = True  # wide shorts join the legs
    merged = geo.limb_extent(m, 10, 55, other_x=[115])
    assert merged.width_px is None and merged.flags == ["limbs_merged"]


def test_border_contact_and_vertical_extent():
    m = np.zeros((100, 50), bool)
    m[10:100, 20:30] = True
    assert geo.touches_border(m) == ["bottom"]
    assert geo.mask_vertical_extent(m) == (10, 99)
    assert geo.mask_vertical_extent(np.zeros((5, 5), bool)) is None


def test_capsule_mask_covers_the_segment():
    cap = geo.capsule_mask((100, 100), [(np.array([20.0, 20.0]), np.array([20.0, 80.0]))], 5)
    assert cap[50, 20] and cap[50, 24] and not cap[50, 30]


def test_row_scale_fit_rejects_an_outlier():
    heights = np.array([170, 160, 145, 120, 90, 50, 8, 8.0])
    rows = 1800 - 8.0 * heights
    rows[-1] += 120  # a lifted foot
    scale = geo.fit_row_scale(rows, heights)
    assert scale is not None
    assert scale.px_per_cm == pytest.approx(8.0, rel=1e-6)
    assert scale.floor_row == pytest.approx(1800, abs=1e-6)
    assert scale.row_of(100) == pytest.approx(1000)
    assert geo.fit_row_scale(rows[:2], heights[:2]) is None


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------


def test_inverse_variance_mean_and_confidence():
    mean, sd = geo.inverse_variance_mean([10.0, 10.0], [1.0, 1.0])
    assert mean == pytest.approx(10.0) and sd == pytest.approx(math.sqrt(0.5))
    mean, sd = geo.inverse_variance_mean([10.0, 14.0], [1.0, 1.0])
    assert mean == pytest.approx(12.0) and sd > 2.0
    assert geo.confidence_from(100, 1.5, []) == "high"
    assert geo.confidence_from(100, 4.0, []) == "medium"
    assert geo.confidence_from(100, 1.5, ["arms_touching_trunk"]) == "medium"
    assert geo.confidence_from(100, 6.0, []) == "low"


def test_catalogue_ids_are_unique_and_labelled():
    ids = [d.id for d in geo.MEASUREMENT_DEFS]
    assert len(ids) == len(set(ids))
    assert all(d.label_pt and d.label_en for d in geo.MEASUREMENT_DEFS)
    assert {"waist_circ_who", "hip_circ", "neck_circ"} <= set(ids)


# ---------------------------------------------------------------------------
# Deformation to the measured profile
# ---------------------------------------------------------------------------


def _trunk_keypoints():
    K = np.zeros((70, 3))
    for name, p in {
        "left_shoulder": (15, 140, 0),
        "right_shoulder": (-15, 140, 0),
        "left_hip": (9, 90, 0),
        "right_hip": (-9, 90, 0),
        "neck": (0, 150, 0),
        "left_ear": (8, 165, 0),
        "right_ear": (-8, 165, 0),
    }.items():
        K[geo.MHR[name]] = p
    return K


def ringed_cylinder(a, b, y0, y1, n=96, rings=86):
    """Elliptic tube along +Y with many rings (so a deformation along Y has vertices to move)."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ys = np.linspace(y0, y1, rings)
    V = np.vstack([np.stack([a * np.cos(t), np.full(n, y), b * np.sin(t)], 1) for y in ys])
    V = np.vstack([V, [[0, y0, 0], [0, y1, 0]]])
    F = []
    for r in range(rings - 1):
        for i in range(n):
            j = (i + 1) % n
            a0, a1, b0, b1 = r * n + i, r * n + j, (r + 1) * n + i, (r + 1) * n + j
            F += [[a0, b0, a1], [a1, b0, b1]]
    cb, ct = len(V) - 2, len(V) - 1
    top = (rings - 1) * n
    for i in range(n):
        j = (i + 1) % n
        F += [[cb, i, j], [ct, top + j, top + i]]
    return V, np.asarray(F)


def test_profile_deformation_makes_the_tape_equal_the_report():
    V, F = ringed_cylinder(15.0, 10.0, 0.0, 170.0)
    K = _trunk_keypoints()
    frame = geo.trunk_frame(K)
    y = geo.level_y(frame, 0.70)
    sec = geo.trunk_section(V, F, K, y)
    assert sec is not None
    target = 1.05 * sec.value_cm
    reported = {"waist_circ_who": {"value": target, "sources": {"correction_wd": [1.08, 1.0]}}}
    deform = geo.profile_deformation({"waist_circ_who": sec}, K, reported)
    V2 = deform.apply(V, body_weight=1.0, limb_weights={})
    sec2 = geo.trunk_section(V2, F, K, y)
    assert sec2 is not None
    assert sec2.value_cm == pytest.approx(target, rel=1e-3)
    # The stretch follows the silhouette: more width than depth.
    assert sec.width_cm and sec.depth_cm and sec2.width_cm and sec2.depth_cm
    assert sec2.width_cm / sec.width_cm > sec2.depth_cm / sec.depth_cm
    # Away from the levels (above the shoulders, far below) nothing moves.
    top = V[:, 1] > frame["shoulder_y"] + 1
    assert np.allclose(V2[top], V[top])
    # The tape loop moves with the body.
    loop = sec.loop_3d()
    assert loop is not None
    g = {"loops": {"waist_circ_who": loop.tolist()}, "segments": {}}
    geo.deform_geometry(g, deform)
    assert geo.polygon_perimeter(
        np.asarray(g["loops"]["waist_circ_who"])[:, [0, 2]]
    ) == pytest.approx(target, rel=1e-3)
    assert deform.to_dict()["targets"]["waist_circ_who"]["target_cm"] == pytest.approx(target)


def test_profile_deformation_of_a_limb_is_radial_and_local():
    V, F = ringed_cylinder(5.0, 5.0, 0.0, 40.0, rings=41)
    p, q = np.array([0.0, 40.0, 0.0]), np.array([0.0, 0.0, 0.0])
    sec = geo.limb_section(V, F, p, q, 0.5)
    assert sec is not None
    limb = geo.LimbScaling("thigh_mid_circ_l", p, q, 0.5, 1.10, "leg_l")
    z = np.zeros(0)
    deform = geo.ProfileDeformation(z, z, z, z, z, [limb])
    V2 = deform.apply(V, body_weight=0.0, limb_weights={"leg_l": 1.0})
    sec2 = geo.limb_section(V2, F, p, q, 0.5)
    assert sec2 is not None
    assert sec2.value_cm == pytest.approx(1.10 * sec.value_cm, rel=1e-3)
    # Other parts (weight 0) are untouched.
    V3 = deform.apply(V, body_weight=0.0, limb_weights={"leg_r": 1.0})
    assert np.allclose(V3, V)


def test_isak_arm_section_uses_acromion_and_records_vertex_ids_and_grad():
    # Tapered frustum along Y from radius 6 (shoulder) to 3 (elbow) so axial gradient > 0
    # and acromion-based midpoint differs from shoulder-based midpoint.
    rings = 41
    ys = np.linspace(100.0, 140.0, rings)
    n = 64
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.vstack(
        [
            np.stack(
                [
                    (3.0 + 3.0 * (y - 100.0) / 40.0) * np.cos(t),
                    np.full(n, y),
                    (3.0 + 3.0 * (y - 100.0) / 40.0) * np.sin(t),
                ],
                1,
            )
            for y in ys
        ]
    )
    V = np.vstack([V, [[0, 100.0, 0], [0, 140.0, 0]]])
    F = []
    for r in range(rings - 1):
        for i in range(n):
            j = (i + 1) % n
            a0, a1, b0, b1 = r * n + i, r * n + j, (r + 1) * n + i, (r + 1) * n + j
            F += [[a0, b0, a1], [a1, b0, b1]]
    cb, ct = len(V) - 2, len(V) - 1
    top = (rings - 1) * n
    for i in range(n):
        j = (i + 1) % n
        F += [[cb, i, j], [ct, top + j, top + i]]
    F = np.asarray(F)

    K_no_ac = _toy_keypoints()
    # Place left arm along Y at (0, 136..102) so it sits inside our frustum [100, 140]
    K_no_ac[geo.MHR["left_shoulder"]] = (0.0, 136.0, 0.0)
    K_no_ac[geo.MHR["left_elbow"]] = (0.0, 102.0, 0.0)
    K_no_ac[geo.MHR["left_wrist"]] = (0.0, 80.0, 0.0)
    sec_fb = geo.limb_section(
        V, F, K_no_ac[geo.MHR["left_shoulder"]], K_no_ac[geo.MHR["left_elbow"]], 0.5
    )
    assert sec_fb is not None

    K_ac = K_no_ac.copy()
    K_ac[geo.MHR["left_acromion"]] = (0.0, 140.0, 0.0)
    K_ac[geo.MHR["left_olecranon"]] = (0.0, 102.0, 0.0)
    K_ac[geo.MHR["left_cubital_fossa"]] = (0.0, 102.0, 0.0)

    # Directly verify the ISAK projection and gradient formulas via measure_mesh-compatible helper
    out_fb, _ = geo.measure_mesh(V, F, K_no_ac)
    # Without acromion, fallback to s=0.5
    assert out_fb["arm_relaxed_circ_l"].level_t == pytest.approx(0.5)
    assert out_fb["arm_relaxed_circ_l"].vertex_ids is not None
    assert len(out_fb["arm_relaxed_circ_l"].vertex_ids) > 5
    assert out_fb["arm_relaxed_circ_l"].axial_grad_cm_per_cm > 0.2

    out_ac, _ = geo.measure_mesh(V, F, K_ac)
    # With acromion at y=140 and shoulder at y=136, ISAK midpoint is y=121 -> s_arm < 0.5 (closer to shoulder)
    assert out_ac["arm_relaxed_circ_l"].level_t is not None
    assert out_ac["arm_relaxed_circ_l"].level_t < 0.5
    assert out_ac["arm_relaxed_circ_l"].value_cm > out_fb["arm_relaxed_circ_l"].value_cm
