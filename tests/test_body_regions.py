"""Tests of vaila/body_regions.py: parts, Hologic cuts, voxel volumes, regional composition."""

import math

import numpy as np
import pytest

from vaila import anthropo_geometry as geo
from vaila import body_regions as br


def box_mesh(x0, x1, y0, y1, z0, z1):
    V = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    F = np.array(
        [
            [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
            [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
        ]
    )  # fmt: skip
    return V, F


def ellipsoid(rx, ry, rz, n_lat=32, n_lon=64):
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
    south = len(V) - 1

    def idx(i, j):
        return 1 + (i - 1) * n_lon + (j % n_lon)

    F = [[0, idx(1, j + 1), idx(1, j)] for j in range(n_lon)]
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            F += [[idx(i, j), idx(i, j + 1), idx(i + 1, j)]]
            F += [[idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)]]
    F += [[south, idx(n_lat - 1, j), idx(n_lat - 1, j + 1)] for j in range(n_lon)]
    return V, np.asarray(F)


def keypoints():
    K = np.zeros((70, 3))
    pts = {
        "left_shoulder": (15, 140, 0),
        "right_shoulder": (-15, 140, 0),
        "left_elbow": (30, 115, 0),
        "right_elbow": (-30, 115, 0),
        "left_wrist": (40, 92, 0),
        "right_wrist": (-40, 92, 0),
        "left_hip": (9, 90, 0),
        "right_hip": (-9, 90, 0),
        "left_knee": (10, 50, 0),
        "right_knee": (-10, 50, 0),
        "left_ankle": (10, 8, 0),
        "right_ankle": (-10, 8, 0),
        "left_acromion": (18, 143, 0),
        "right_acromion": (-18, 143, 0),
        "neck": (0, 150, 0),
        "left_ear": (8, 165, 0),
        "right_ear": (-8, 165, 0),
    }
    for name, p in pts.items():
        K[geo.MHR[name]] = p
    return K


def test_skin_matrix_and_part_weights():
    W = br.skin_matrix(3, [0, 0, 1, 2], [0, 1, 1, 2], [0.25, 0.75, 1.0, 1.0], 3)
    assert W.shape == (3, 3) and W[0].tolist() == [0.25, 0.75, 0.0]
    jparts = np.array([br.PART_INDEX["trunk"], br.PART_INDEX["arm_l"], -1])
    PW = br.part_weights(W, jparts)
    assert PW[0, br.PART_INDEX["arm_l"]] == pytest.approx(0.75)
    assert np.allclose(PW[:2].sum(axis=1), 1.0)


def test_joint_parts_follow_the_skeleton():
    K = keypoints()
    # One vertex per joint: hand, head, thigh, pelvis, left foot.
    V = np.array([[45, 95, 0], [0, 170, 0], [-12, 70, 0], [0, 95, 0], [12, 5, 5]], float)
    W = np.eye(5, dtype=np.float32)
    parts = [br.PARTS[i] for i in br.joint_parts(V, W, K)]
    assert parts == ["arm_l", "head", "leg_r", "trunk", "leg_l"]


def test_hologic_leg_cut():
    K = keypoints()
    crotch = br.crotch_y_of(K)
    assert crotch == pytest.approx(90 - 0.25 * 40)
    pts = np.array([[10, 60, 0], [-10, 60, 0], [5, 95, 0], [20, 88, 0], [0, 70, 0]], float)
    side = br.leg_side(pts, K, crotch)
    # thigh L, thigh R, belly (above the cut), lateral hip below the line through the joint, midline
    assert side.tolist() == [1, -1, 0, 1, 0]
    base = np.full(len(pts), br.PART_INDEX["trunk"])
    base[0] = br.PART_INDEX["arm_l"]  # a hand next to the thigh stays an arm
    lab = br.assign_parts(pts, base, K, crotch)
    assert [br.PARTS[i] for i in lab] == ["arm_l", "leg_r", "trunk", "leg_l", "trunk"]


def test_voxel_volume_of_a_box_and_an_ellipsoid():
    V, F = box_mesh(0.3, 10.3, 0, 20, 0.1, 5.1)
    _c, w = br.voxel_grid(V, F, step=0.5)
    assert w.sum() * 0.125 == pytest.approx(1000.0, rel=0.01)
    V, F = ellipsoid(10.0, 30.0, 8.0)
    exact = 4.0 / 3.0 * math.pi * 10 * 30 * 8
    _c, w = br.voxel_grid(V, F, step=1.0)
    assert w.sum() == pytest.approx(geo.mesh_volume(V, F), rel=0.01)
    assert geo.mesh_volume(V, F) == pytest.approx(exact, rel=0.02)
    centers = br.voxel_centers(V, F, step=1.0)
    assert len(centers) == pytest.approx(geo.mesh_volume(V, F), rel=0.03)


def test_region_levels_follow_the_hologic_rule():
    lv = br.region_levels(keypoints())
    h = lv.android_height
    assert h == pytest.approx(0.20 * (lv.chin_y - lv.pelvic_y))
    assert lv.gynoid_top == pytest.approx(lv.pelvic_y - 1.5 * h)
    assert lv.gynoid_top - lv.gynoid_bottom == pytest.approx(2 * h)


def test_region_volumes_split_the_body():
    V, F = ellipsoid(18.0, 85.0, 12.0)
    V = V + np.array([0.0, 85.0, 0.0])
    labels = np.full(len(V), br.PART_INDEX["trunk"])
    vols = br.region_volumes(V, F, labels, keypoints(), step=1.0)
    total = sum(vols["parts"].values())
    assert total == pytest.approx(vols["total"])
    assert vols["total"] == pytest.approx(geo.mesh_volume(V, F) / 1000.0, rel=0.03)
    assert vols["parts"]["leg_l"] > 0 and vols["parts"]["leg_l"] == pytest.approx(
        vols["parts"]["leg_r"], rel=0.05
    )
    assert 0 < vols["android"] < vols["parts"]["trunk"]
    assert vols["gynoid"] > 0


def _volumes():
    return {
        "parts": {
            "head": 4.3,
            "trunk": 38.0,
            "arm_l": 3.8,
            "arm_r": 3.8,
            "leg_l": 13.6,
            "leg_r": 13.6,
        },
        "android": 6.9,
        "gynoid": 10.7,
        "total": 77.1,
        "levels": {},
    }


def test_regional_composition_adds_up():
    out = br.regional_composition(
        _volumes(),
        sex="male",
        age=25,
        height_cm=175,
        mass_kg=75,
        body_fat_pct=23.8,
        body_fat_sd=4.5,
        fat_mass_kg=17.85,
    )
    rows = out["rows"]
    assert rows["total"]["mass_kg"] == pytest.approx(75.0, abs=0.01)
    assert rows["total"]["fat_kg"] == pytest.approx(17.85, abs=0.01)
    parts = ("head", "trunk", "arm_l", "arm_r", "leg_l", "leg_r")
    assert sum(rows[p]["mass_kg"] for p in parts) == pytest.approx(75.0, abs=0.01)
    # Men 18-29 at ~24 %: legs fatter than arms, head near 24 % (DXA's fixed head fat).
    assert rows["leg_l"]["fat_pct"] > rows["arm_l"]["fat_pct"]
    assert rows["head"]["fat_pct"] == pytest.approx(24.0, abs=0.5)
    idx = out["indices"]
    assert idx["fmi"] == pytest.approx(17.85 / 1.75**2, rel=1e-3)
    assert idx["ag_ratio"] == pytest.approx(
        rows["android"]["fat_pct"] / rows["gynoid"]["fat_pct"], rel=1e-3
    )
    assert out["percentiles"]["total_fat_pct"] is not None
    assert out["warnings"] == []


def test_regional_composition_flags_age_and_volume():
    vols = _volumes()
    vols["parts"] = {k: 1.4 * v for k, v in vols["parts"].items()}
    out = br.regional_composition(
        vols,
        sex="female",
        age=70,
        height_cm=160,
        mass_kg=60,
        body_fat_pct=35.0,
        body_fat_sd=5.0,
        fat_mass_kg=21.0,
    )
    assert out["age_band"] == "50-59"
    assert any("outside" in w for w in out["warnings"])
    assert any("rescaled" in w for w in out["warnings"])
    assert out["rows"]["total"]["mass_kg"] == pytest.approx(60.0, abs=0.01)


def test_percentile_of():
    qs = [5, 10, 25, 50, 75, 90, 95]
    table = [1, 2, 3, 4, 5, 6, 7]
    assert br.percentile_of(4.0, table, qs) == "50"
    assert br.percentile_of(0.5, table, qs) == "<5"
    assert br.percentile_of(9.0, table, qs) == ">95"
    assert br.percentile_of(None, table, qs) is None


def test_nhanes_tables_are_complete():
    for sex in ("male", "female"):
        for band in ("18-29", "30-39", "40-49", "50-59"):
            row = br.NHANES_REGIONAL_FAT[sex][band]
            for region in ("arms", "legs", "trunk", "android", "gynoid"):
                a, b, sd = row[region]
                assert 0.5 < b < 1.5 and 0 < sd < 5
            # DXA head fat barely follows body fat (a near-constant ~22 %).
            assert row["head"][1] < 0.1 and 20 < row["head"][0] < 24
            pct = br.NHANES_PERCENTILES[sex][band]
            for col in ("total", "fmi", "ffmi", "almi", "ag_ratio", "trunk_legs_pf"):
                assert pct[col] == sorted(pct[col])


def test_trunk_air_has_no_mass():
    def model(air_l):
        return br.regional_composition(
            _volumes(),
            sex="male",
            age=25,
            height_cm=175,
            mass_kg=75,
            body_fat_pct=23.8,
            body_fat_sd=4.5,
            fat_mass_kg=17.85,
            air_l=air_l,
        )

    dry, wet = model(0.0), model(1.6)
    assert wet["air_l"] == 1.6 and dry["air_l"] == 0.0
    # Same weighed mass, but less tissue volume: a larger volume-to-mass factor and a lighter trunk.
    assert wet["rows"]["total"]["mass_kg"] == pytest.approx(75.0, abs=0.01)
    assert wet["volume_to_mass_factor"] > dry["volume_to_mass_factor"]
    assert wet["rows"]["trunk"]["mass_kg"] < dry["rows"]["trunk"]["mass_kg"]
    assert wet["rows"]["leg_l"]["mass_kg"] > dry["rows"]["leg_l"]["mass_kg"]
    assert wet["rows"]["trunk"]["volume_l"] == dry["rows"]["trunk"]["volume_l"]  # geometry kept
