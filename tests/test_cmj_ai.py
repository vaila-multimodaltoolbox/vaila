"""
Project: vailá
Script: test_cmj_ai.py

Author: Prof. Paulo R. P. Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila
Creation Date: 01 December 2026
Update Date: 02 December 2026
Version: 0.4.19

Description:
    Tests of ``vaila/cmj_ai.py`` (AI backends and checks of the CMJ-from-video pipeline). The
    synthetic tests need no GPU. The real-data test runs the whole backend chain on one jump
    video and is skipped unless CUDA, the data folder and ``VAILA_CMJ_AI_SLOW=1`` are present.

Usage:
    uv run --no-sync pytest tests/test_cmj_ai.py -v
    VAILA_CMJ_AI_SLOW=1 uv run --no-sync pytest tests/test_cmj_ai.py -v   # real data + GPU

License:
    This program is licensed under the GNU Affero General Public License v3.0.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vaila import cmj_ai

FPS = 119.88


def test_mp33_names():
    assert len(cmj_ai.MP33_NAMES) == 33
    assert len(set(cmj_ai.MP33_NAMES)) == 33
    assert cmj_ai.MP33_NAMES[0] == "nose"
    assert cmj_ai.MP33_NAMES[-1] == "right_foot_index"
    assert cmj_ai.MP33_NAMES[31] == "left_foot_index"


def test_mapping_tables_only_use_mp33_names():
    assert set(cmj_ai.SAPIENS2_TO_MP33) <= set(cmj_ai.MP33_NAMES)
    assert set(cmj_ai.MHR70_TO_MP33) <= set(cmj_ai.MP33_NAMES)
    # every name but the mouth is mapped from MHR70 (it has no mouth keypoints)
    assert set(cmj_ai.MP33_NAMES) - set(cmj_ai.MHR70_TO_MP33) == {"mouth_left", "mouth_right"}
    assert set(cmj_ai.MP33_NAMES) == set(cmj_ai.SAPIENS2_TO_MP33)


def _sapiens_wide(n: int) -> pd.DataFrame:
    base = {
        "nose": (300, 100),
        "left_eye": (310, 95),
        "right_eye": (290, 95),
        "left_ear": (320, 100),
        "right_ear": (280, 100),
        "left_shoulder": (340, 150),
        "right_shoulder": (260, 150),
        "left_wrist": (350, 300),
        "right_wrist": (250, 300),
        "left_hip": (330, 330),
        "right_hip": (270, 330),
        "left_heel": (330, 600),
        "right_heel": (270, 600),
        "left_big_toe": (340, 610),
        "right_big_toe": (260, 610),
        "left_thumb_third_joint": (345, 310),
        "l_inner_end_of_upper_lash_line": (305, 95),
        "l_outer_corner_of_mouth": (308, 120),
    }
    cols: dict[str, np.ndarray] = {"frame": np.arange(n)}
    for name, (x, y) in base.items():
        cols[f"{name}_x"] = np.full(n, float(x))
        cols[f"{name}_y"] = np.full(n, float(y)) + np.arange(n)
    return pd.DataFrame(cols)


def test_sapiens2_to_mp33_long_wide_mapping():
    wide = _sapiens_wide(5)
    wide = wide.iloc[[0, 1, 3, 4]].reset_index(drop=True)  # frame 2 missing
    wide.loc[2, "left_heel_x"] = np.nan  # a low-confidence point
    out = cmj_ai.sapiens2_to_mp33(wide, 6)
    assert len(out) == 6
    assert list(out["frame_index"]) == list(range(6))
    assert out.shape[1] == 1 + 33 * 3
    assert out.loc[0, "nose_x"] == 300 and out.loc[3, "nose_y"] == 103
    assert np.isnan(out.loc[2, "nose_x"]) and np.isnan(out.loc[5, "nose_x"])
    # heel keeps its frame alignment; the NaN point stays NaN (no fabricated value)
    assert out.loc[4, "left_heel_y"] == 604
    assert np.isnan(out.loc[3, "left_heel_x"]) and np.isnan(out.loc[3, "left_heel_y"])
    # foot_index <- big toe, eye_inner <- inner lash line, eye_outer falls back to the eye
    assert out.loc[0, "left_foot_index_x"] == 340
    assert out.loc[0, "left_eye_inner_x"] == 305
    assert out.loc[0, "left_eye_outer_x"] == 310
    assert out.loc[0, "mouth_left_x"] == 308
    # thumb from the hand keypoint, pinky/index fall back to the wrist
    assert out.loc[0, "left_thumb_x"] == 345
    assert out.loc[0, "left_pinky_x"] == 350
    # absent right-hand keypoints with no wrist fallback of their own stay NaN-free via wrist
    assert out.loc[0, "right_index_x"] == 250
    assert out["nose_z"].isna().all()


def test_sapiens2_nan_heel_falls_back_to_nothing():
    wide = _sapiens_wide(3)
    wide.loc[1, "left_heel_x"] = np.nan
    out = cmj_ai.sapiens2_to_mp33(wide, 3)
    assert np.isnan(out.loc[1, "left_heel_x"])
    assert out.loc[0, "left_heel_x"] == 330


def _mhr_long(n: int) -> pd.DataFrame:
    pts = {
        "nose": (300, 100),
        "left-eye": (310, 95),
        "right-eye": (290, 95),
        "left-ear": (320, 100),
        "right-ear": (280, 100),
        "left-shoulder": (340, 150),
        "right-shoulder": (260, 150),
        "left-wrist": (350, 300),
        "left-hip": (330, 330),
        "left-heel": (330, 600),
        "left-big-toe-tip": (340, 610),
        "left-pinky-third-joint": (352, 305),
    }
    rows = []
    for pid in (0, 1):
        for f in range(n):
            for k, (name, (x, y)) in enumerate(pts.items()):
                off = 1000 if pid == 1 else 0
                rows.append((f, pid, k, name, x + off, y + f))
    return pd.DataFrame(
        rows, columns=pd.Index(["frame", "person_id", "kpt_idx", "kpt_name", "x_px", "y_px"])
    )


def test_mhr70_to_mp33_mapping_selects_person():
    out = cmj_ai.mhr70_to_mp33(_mhr_long(4), person_id=0, n_frames=5)
    assert len(out) == 5
    assert out.loc[2, "left_foot_index_x"] == 340 and out.loc[2, "left_foot_index_y"] == 612
    assert out.loc[0, "left_pinky_x"] == 352  # hand keypoint present
    assert out.loc[0, "left_index_x"] == 350  # falls back to the wrist
    assert out.loc[0, "left_eye_inner_x"] == 310 and out.loc[0, "left_eye_outer_x"] == 310
    assert out["mouth_left_x"].isna().all() and out["mouth_right_y"].isna().all()
    assert np.isnan(out.loc[4, "nose_x"])  # the table has 4 frames, the video 5
    other = cmj_ai.mhr70_to_mp33(_mhr_long(4), person_id=1, n_frames=4)
    assert other.loc[0, "nose_x"] == 1300


def _tracks() -> pd.DataFrame:
    rows = []
    for f in range(100):
        rows.append((f, 0, 330.0 + (f % 3), 950.0))  # the jumper, near the spot, all frames
        if f < 90:
            rows.append((f, 1, 900.0, 500.0))  # a bystander far away
        if f < 20:
            rows.append((f, 2, 320.0, 940.0))  # a flicker exactly at the spot, 20 % of frames
    return pd.DataFrame(rows, columns=pd.Index(["frame", "person_id", "x", "y"]))


def test_select_person_id_rule():
    tr = _tracks()
    assert cmj_ai.select_person_id(tr, (325.0, 940.0), 100) == 0
    # the flicker is closer to the spot but present in <30 % of frames: dropped
    assert cmj_ai.select_person_id(tr[tr.person_id != 0], (325.0, 940.0), 100) == 1
    # no spot: most frames wins
    assert cmj_ai.select_person_id(tr, None, 100) == 0
    assert cmj_ai.select_person_id(tr.iloc[0:0], (1, 1), 10) is None


def test_select_person_id_accepts_sam_bbox_columns():
    sam = pd.DataFrame(
        {
            "frame": [0, 1, 0, 1],
            "obj_id": [0, 0, 3, 3],
            "x_px": [200.0, 201.0, 700.0, 700.0],
            "y_px": [400.0, 400.0, 100.0, 100.0],
            "w_px": [200.0, 200.0, 50.0, 50.0],
            "h_px": [550.0, 550.0, 60.0, 60.0],
        }
    )
    assert cmj_ai.select_person_id(sam, (300.0, 950.0), 2) == 0


def test_sam_run_folder_accepts_the_stem_subfolder_or_the_output_itself(tmp_path):
    out = tmp_path / "x_sam3"
    assert cmj_ai._sam_run_folder(out, "clip") is None
    (out / "clip").mkdir(parents=True)
    assert cmj_ai._sam_run_folder(out, "clip") is None  # folder exists, no tracks yet
    (out / "clip" / "sam_tracks.csv").write_text("frame,person_id,x,y\n", encoding="utf-8")
    assert cmj_ai._sam_run_folder(out, "clip") == out / "clip"
    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "sam_tracks.csv").write_text("frame,person_id,x,y\n", encoding="utf-8")
    assert cmj_ai._sam_run_folder(flat, "clip") == flat


def test_sam3_silhouette_finds_the_run_vaila_sam_writes_under_the_stem(tmp_path, monkeypatch):
    """vaila_sam.py writes <out>/<stem>/sam_tracks.csv; the stage must not be reported failed."""
    n = 6
    roi = tmp_path / "clip.mp4"
    roi.write_bytes(b"")

    class _Mod:
        @staticmethod
        def build_sam_command(video, sam_out, **_kw):
            return ["fake", str(sam_out)]

    def fake_run(cmd, log_path):
        run = Path(cmd[1]) / "clip"
        run.mkdir(parents=True)
        pd.DataFrame({"frame": range(n), "person_id": 0, "x": 330.0, "y": 950.0}).to_csv(
            run / "sam_tracks.csv", index=False
        )
        return 0

    monkeypatch.setattr(cmj_ai, "_run_logged", fake_run)
    monkeypatch.setattr(cmj_ai, "_sibling", lambda name: _Mod)
    monkeypatch.setattr(cmj_ai, "_video_info", lambda v: (n, 640, 1000, 120.0))
    table, sam_dir = cmj_ai.sam3_silhouette(roi, tmp_path / "work", spot_xy=(330.0, 950.0))
    assert sam_dir == (tmp_path / "work" / "clip_sam3" / "clip").resolve()
    assert len(table) == n and (table["person_id"] == 0).all()

    def failing_run(cmd, log_path):
        return 1

    monkeypatch.setattr(cmj_ai, "_run_logged", failing_run)
    with pytest.raises(RuntimeError, match="SAM 3 stage failed"):
        cmj_ai.sam3_silhouette(roi, tmp_path / "work2", spot_xy=(330.0, 950.0))


def _bottom_row_signal(n=600, takeoff=300, flight_s=0.5, floor=980.0, peak_px=90.0, seed=1):
    rng = np.random.default_rng(seed)
    sig = floor + rng.normal(0.0, 0.4, n)
    n_fl = int(round(flight_s * FPS))
    t = (np.arange(n_fl) + 0.5) / n_fl
    sig[takeoff : takeoff + n_fl] = floor - 4.0 * peak_px * t * (1 - t) + rng.normal(0, 0.4, n_fl)
    return sig, takeoff, takeoff + n_fl


def test_silhouette_foot_events_exact_frames_and_flight():
    sig, t0, t1 = _bottom_row_signal()
    ev = cmj_ai.silhouette_foot_events(sig, FPS)
    assert ev["source"] == "sam3_silhouette"
    assert abs(ev["takeoff_frame"] - t0) <= 1
    assert abs(ev["landing_frame"] - t1) <= 1
    assert ev["flight_time_s"] == pytest.approx((ev["landing_frame"] - ev["takeoff_frame"]) / FPS)
    assert ev["flight_time_s"] == pytest.approx((t1 - t0) / FPS, abs=3 / FPS)
    assert ev["baseline_row_px"] == pytest.approx(980.0, abs=0.5)
    assert ev["tol_px"] >= 2.0
    h = cmj_ai.flight_height_m(ev["flight_time_s"])
    assert h == pytest.approx(9.80665 * ((t1 - t0) / FPS) ** 2 / 8, rel=0.05)


def test_silhouette_foot_events_noise_only_finds_no_flight():
    rng = np.random.default_rng(3)
    sig = 980.0 + rng.normal(0.0, 0.8, 600)
    ev = cmj_ai.silhouette_foot_events(sig, FPS)
    assert ev["takeoff_frame"] is None and ev["landing_frame"] is None
    assert ev["note"]


def test_silhouette_foot_events_shallow_offset_after_landing_is_not_the_flight():
    sig, t0, t1 = _bottom_row_signal(n=900, takeoff=300, flight_s=0.45)
    sig[t1:] -= 3.5  # the child stands a few px higher after the landing
    ev = cmj_ai.silhouette_foot_events(sig, FPS)
    assert abs(ev["takeoff_frame"] - t0) <= 1
    assert abs(ev["landing_frame"] - t1) <= 2


def test_silhouette_foot_events_bridges_short_gaps_and_handles_empty_baseline():
    sig, t0, t1 = _bottom_row_signal()
    sig[t0 + 20 : t0 + 22] = np.nan
    ev = cmj_ai.silhouette_foot_events(sig, FPS)
    assert abs(ev["takeoff_frame"] - t0) <= 1 and abs(ev["landing_frame"] - t1) <= 1
    bad = cmj_ai.silhouette_foot_events(np.full(100, np.nan), FPS)
    assert bad["takeoff_frame"] is None and "baseline" in bad["note"]


def test_depth_plane_ratio_with_fake_depth(monkeypatch):
    # floor depth grows linearly with the row: z(row) = 0.01 * row; a person blob in the middle
    h, w = 400, 300
    z = np.repeat((0.01 * np.arange(h, dtype=np.float32))[:, None], w, axis=1) + 0.5
    z[150:350, 120:180] = 0.1  # the person (very near)
    monkeypatch.setattr(cmj_ai, "_depth_map", lambda frame, model, device: z.copy())
    mask = np.zeros((h, w), bool)
    mask[150:350, 120:180] = True
    frame = np.zeros((h, w, 3), np.uint8)
    out = cmj_ai.depth_plane_ratio(
        frame, heel_row_px=320.0, rod_base_row_px=280.0, person_mask=mask, margin_px=10
    )
    assert out["delta_rows"] == pytest.approx(40.0)
    assert out["z_heel_floor"] == pytest.approx(0.01 * 320 + 0.5, rel=1e-4)
    assert out["z_rod_floor"] == pytest.approx(0.01 * 280 + 0.5, rel=1e-4)
    assert out["ratio"] == pytest.approx((0.01 * 320 + 0.5) / (0.01 * 280 + 0.5), rel=1e-4)


def test_depth_plane_ratio_same_row_skips_the_model(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("the model must not run when the rows are equal")

    monkeypatch.setattr(cmj_ai, "_depth_map", boom)
    out = cmj_ai.depth_plane_ratio(
        np.zeros((10, 10, 3), np.uint8), heel_row_px=941.0, rod_base_row_px=940.0
    )
    assert out["ratio"] == 1.0 and out["note"] and out["delta_rows"] == pytest.approx(1.0)


def test_depth_plane_ratio_nan_when_no_floor_pixels(monkeypatch):
    z = np.full((50, 50), 2.0, np.float32)
    monkeypatch.setattr(cmj_ai, "_depth_map", lambda *_a: z)
    mask = np.ones((50, 50), bool)  # everything is the person
    out = cmj_ai.depth_plane_ratio(
        np.zeros((50, 50, 3), np.uint8), heel_row_px=30.0, rod_base_row_px=10.0, person_mask=mask
    )
    assert np.isnan(out["ratio"]) and out["note"]


def _synthetic_scene(n=6, focal=1250.0, width=638, height=1072):
    """A standing body in camera space (y down) at 3.5 m, with the 70 MHR names it needs."""
    z0 = 3.5
    body = {
        "left-ear": (0.05, -1.55),
        "right-ear": (-0.05, -1.55),
        "left-shoulder": (0.15, -1.35),
        "right-shoulder": (-0.15, -1.35),
        "left-elbow": (0.2, -1.1),
        "right-elbow": (-0.2, -1.1),
        "left-wrist": (0.22, -0.9),
        "right-wrist": (-0.22, -0.9),
        "left-hip": (0.1, -0.9),
        "right-hip": (-0.1, -0.9),
        "left-knee": (0.1, -0.5),
        "right-knee": (-0.1, -0.5),
        "left-ankle": (0.1, -0.1),
        "right-ankle": (-0.1, -0.1),
        "left-big-toe-tip": (0.1, 0.0),
        "right-big-toe-tip": (-0.1, 0.0),
    }
    rows3, rows2 = [], []
    for f in range(n):
        for k, (name, (x, y)) in enumerate(body.items()):
            ycam = y + 1.0 - 0.02 * f  # camera height 1 m, rising
            xcam, zcam = x + 0.05, z0 + 0.01 * f
            u = focal * xcam / zcam + width / 2
            v = focal * ycam / zcam + height / 2
            rows3.append((f, 0, k, name, xcam, ycam, zcam))
            rows2.append((f, 0, k, name, u, v))
    k3 = pd.DataFrame(
        rows3,
        columns=pd.Index(
            ["frame", "person_id", "kpt_idx", "kpt_name", "xcam_m", "ycam_m", "zcam_m"]
        ),
    )
    k2 = pd.DataFrame(
        rows2, columns=pd.Index(["frame", "person_id", "kpt_idx", "kpt_name", "x_px", "y_px"])
    )
    cam = pd.DataFrame({"frame": range(n), "person_id": 0, "focal_length_px": focal})
    return k3, k2, cam, focal, width, height


def test_project_pinhole():
    u, v = cmj_ai.project_pinhole(np.array([[0.5, -0.2, 2.0], [0, 0, -1.0]]), 1000.0, 320.0, 536.0)
    assert u[0] == pytest.approx(570.0) and v[0] == pytest.approx(436.0)
    assert np.isnan(u[1]) and np.isnan(v[1])  # behind the camera


def test_sam3d_com_projection_matches_a_hand_computed_pinhole_com():
    k3, k2, cam, focal, w, h = _synthetic_scene()
    cgx, cgy = cmj_ai.sam3d_com_pixels(k3, cam, 0, w, h, 6)
    assert np.isfinite(cgx).all() and np.isfinite(cgy).all()
    # CoM computed independently in camera space with the same segment definition
    pts = cmj_ai._points_by_name(k3, 0, 6)
    com = cmj_ai.com_track(pts)
    u, v = cmj_ai.project_pinhole(com, focal, w / 2, h / 2)
    assert np.allclose(cgx, u) and np.allclose(cgy, v)
    # sanity: the CoM sits between the hips and the shoulders in the image (y down)
    hips_v = 0.5 * (
        k2[k2.kpt_name == "left-hip"].y_px.to_numpy()
        + k2[k2.kpt_name == "right-hip"].y_px.to_numpy()
    )
    sh_v = 0.5 * (
        k2[k2.kpt_name == "left-shoulder"].y_px.to_numpy()
        + k2[k2.kpt_name == "right-shoulder"].y_px.to_numpy()
    )
    assert (cgy < hips_v + 60).all() and (cgy > sh_v - 5).all()
    err = cmj_ai.sam3d_reprojection_error_px(k3, k2, cam, 0, w, h)
    assert err < 1e-6
    # a wrong principal point (corner convention) would show as an error of about 0.7 px
    assert cmj_ai.sam3d_reprojection_error_px(k3, k2, cam, 0, w + 1, h + 1) == pytest.approx(
        np.hypot(0.5, 0.5), abs=1e-6
    )


def test_empty_pose_frame_shape():
    df = cmj_ai.empty_pose_frame(7, with_cg=True)
    assert df.shape == (7, 1 + 33 * 3 + 2)
    assert df["frame_index"].tolist() == list(range(7))


def test_coco17_to_mp33_mapping_and_feet_fallback():
    uv = np.column_stack([np.arange(17) * 10.0, np.arange(17) * 100.0])
    z = np.arange(17) / 10.0
    xy, dz = cmj_ai.coco17_to_mp33(uv, z)
    assert set(xy) == set(cmj_ai.MP33_NAMES) and set(dz) == set(cmj_ai.MP33_NAMES)
    assert xy["nose"] == (0.0, 0.0) and xy["right_ankle"] == (160.0, 1600.0)
    # heel / foot_index are the ankle, hand points the wrist, mouth the nose, eye corners the eye
    assert xy["left_heel"] == xy["left_foot_index"] == xy["left_ankle"]
    assert xy["right_thumb"] == xy["right_pinky"] == xy["right_wrist"]
    assert xy["mouth_left"] == xy["nose"]
    assert xy["left_eye_inner"] == xy["left_eye_outer"] == xy["left_eye"]
    assert dz["left_hip"] == pytest.approx(1.1)
    _xy, dz_none = cmj_ai.coco17_to_mp33(uv)
    assert np.isnan(dz_none["nose"])


def test_pick_nearest_person_by_feet_and_confidence():
    def person(x, y, conf=0.9):
        kp = np.zeros((17, 3))
        kp[:, 0], kp[:, 1], kp[:, 2] = x, y - np.arange(17) * 5, conf
        kp[[15, 16], 1] = y
        return kp

    people = {1: person(300, 950), 2: person(40, 400), 3: person(320, 940, conf=0.05)}
    best = cmj_ai._pick_nearest_person(people, (325.0, 940.0), 0.3)
    assert best is not None and best[15, 0] == 300  # id 3 is closest but below the confidence
    assert cmj_ai._pick_nearest_person({}, None, 0.3) is None
    best_no_spot = cmj_ai._pick_nearest_person(people, None, 0.3)
    assert best_no_spot is not None


def _cam_scene(n=60, rise=0.2, takeoff=30, flight=20, z0=3.0, cam_h=1.0):
    """A rigid standing body seen by a camera (x right, y DOWN, z forward) with a jump."""
    heights = {
        "nose": 1.55, "left_eye": 1.58, "right_eye": 1.58, "left_ear": 1.55, "right_ear": 1.55,
        "left_shoulder": 1.35, "right_shoulder": 1.35, "left_elbow": 1.1, "right_elbow": 1.1,
        "left_wrist": 0.9, "right_wrist": 0.9, "left_hip": 0.9, "right_hip": 0.9,
        "left_knee": 0.5, "right_knee": 0.5, "left_ankle": 0.1, "right_ankle": 0.1,
        "left_heel": 0.05, "right_heel": 0.05, "left_foot_index": 0.03, "right_foot_index": 0.03,
    }  # fmt: skip
    xyz = np.zeros((n, 33, 3))
    for k, name in enumerate(cmj_ai.MP33_NAMES):
        h = heights.get(name, heights.get(name.replace("_pinky", "_wrist"), 0.9))
        if "pinky" in name or "index" in name and "foot" not in name or "thumb" in name:
            h = 0.9
        if "mouth" in name or "inner" in name or "outer" in name:
            h = 1.52
        side = 0.1 if name.startswith("left") else -0.1
        d = np.zeros(n)
        t = np.arange(flight)
        d[takeoff : takeoff + flight] = rise * 4 * (t / flight) * (1 - t / flight)
        xyz[:, k, 0] = side + 0.3
        xyz[:, k, 1] = -(h + d - cam_h)  # camera y down: a point above the camera has y < 0
        xyz[:, k, 2] = z0
    return xyz


def test_camera_to_metric_pose_axes_floor_and_com():
    xyz = _cam_scene(rise=0.2)
    df, info = cmj_ai.camera_to_metric_pose(np.arange(60), xyz, 60)
    assert df.shape[0] == 60 and "cg_y" in df.columns
    # y up, 0 at the lowest foot point of the quiet stance (foot_index 0.03 m above the true floor)
    assert df["left_foot_index_y"].iloc[:30].median() == pytest.approx(0.0, abs=1e-9)
    assert df["left_hip_y"].iloc[:30].median() == pytest.approx(0.87, abs=1e-9)
    # x right, zero at the median hip x; z is the camera depth
    assert df["left_hip_x"].iloc[0] == pytest.approx(0.1) and df["right_hip_x"].iloc[0] == -0.1
    assert df["nose_z"].iloc[0] == pytest.approx(3.0) and info["hip_depth_quiet_m"] == 3.0
    # the rise of the hip in flight is the true 0.2 m, the CoM follows
    rise_hip = df["left_hip_y"].max() - df["left_hip_y"].iloc[:30].median()
    rise_com = df["cg_y"].max() - df["cg_y"].iloc[:30].median()
    assert rise_hip == pytest.approx(0.2, abs=0.01) and rise_com == pytest.approx(0.2, abs=0.01)
    assert 0.5 < df["cg_y"].iloc[0] < 1.2


def test_camera_to_metric_pose_coco17_and_missing_frames():
    xyz33 = _cam_scene(n=20, takeoff=8, flight=6)
    names = cmj_ai.MP33_NAMES
    xyz17 = np.stack([xyz33[:, names.index(n)] for n in cmj_ai._COCO17_TO_MP33], axis=1)
    frames = np.arange(3, 17)  # the table covers frames 3-16 of a 20-frame video
    df, _info = cmj_ai.camera_to_metric_pose(frames, xyz17[frames], 20, baseline_window=(3, 10))
    assert df["left_heel_y"].iloc[3:17].notna().all() and df["left_heel_y"].iloc[:3].isna().all()
    assert np.allclose(df["left_heel_y"].iloc[3:17], df["left_ankle_y"].iloc[3:17])  # heel = ankle
    with pytest.raises(ValueError):
        cmj_ai.camera_to_metric_pose(np.arange(2), np.zeros((2, 5, 3)), 2)


def test_roi_pose_to_full_pixels_uses_the_crop():
    from vaila.cmj_calibration import CropInfo

    pose = cmj_ai.empty_pose_frame(2)
    pose["nose_x"], pose["nose_y"] = [0.0, 638.0], [0.0, 1072.0]
    crop = CropInfo(x=687.0, y=3.0, w=637.0, h=1072.0, out_w=638, out_h=1072)
    out = cmj_ai.roi_pose_to_full_pixels(pose, crop)
    assert list(out.columns[:3]) == ["frame", "p0_x", "p0_y"] and out.shape[1] == 1 + 66
    assert out["p0_x"].tolist() == pytest.approx([687.0, 1324.0])
    assert out["p0_y"].tolist() == pytest.approx([3.0, 1075.0])
    ident = cmj_ai.roi_pose_to_full_pixels(pose, None)
    assert ident["p0_x"].tolist() == [0.0, 638.0]


def test_yolo3d_mono_pose_with_a_fake_yolo_depth3d(tmp_path, monkeypatch):
    n = 60
    xyz = _cam_scene(n=n)
    seen = {}

    def fake_run(cmd, log_path):
        seen["cmd"] = list(cmd)
        out = Path(cmd[cmd.index("-o") + 1]) / "yolodepth3d_20261201_000000"
        out.mkdir(parents=True)
        cols = ["frame"] + [f"p{m}_{a}" for m in range(33) for a in "xyz"]
        data = np.column_stack([np.arange(n), xyz.reshape(n, -1)])
        pd.DataFrame(data, columns=pd.Index(cols)).to_csv(
            out / "v_yolodepth3d_cam.csv", index=False
        )
        summary = {
            "people": {"0": {"camera": {"source": "--focal-px", "focal_px": [1300.0, 1300.0]}}}
        }
        (out / "v_yolodepth3d_summary.json").write_text(__import__("json").dumps(summary))
        return 0

    monkeypatch.setattr(cmj_ai, "_run_logged", fake_run)
    monkeypatch.setattr(cmj_ai, "_video_info", lambda v: (n, 638, 1072, 119.88))

    class Calib:
        crop = None
        meters_per_pixel = 0.0022522

    from vaila.cmj_calibration import CropInfo

    Calib.crop = CropInfo(x=687.0, y=3.0, w=637.0, h=1072.0, out_w=638, out_h=1072)
    pose = cmj_ai.empty_pose_frame(n)
    pose["nose_x"], pose["nose_y"] = 300.0, 100.0
    res = cmj_ai.yolo3d_mono_pose(
        tmp_path / "roi.mp4",
        tmp_path / "w",
        calib=Calib,
        pose_csv_px=pose,
        focal_px=1300.0,
        full_video=tmp_path / "full.mp4",
    )
    assert res.units == "m" and res.source == "yolo3d_mono" and len(res.df) == n
    assert "--focal-px" in seen["cmd"] and "--pixels" in seen["cmd"]
    assert str(tmp_path / "full.mp4") in seen["cmd"]  # runs on the uncropped video
    px = pd.read_csv(tmp_path / "w" / "full_pose_full_px.csv")
    assert px["p0_x"].iloc[0] == pytest.approx(687.0 + 300.0 * 637 / 638)
    assert res.meta["source"] == "monocular_depth" and res.meta["focal_px"] == 1300.0
    assert res.meta["meters_per_pixel"] == pytest.approx(3.0 / 1300.0)
    assert any("pole scale" in note for note in res.notes)
    assert res.df["cg_y"].notna().all()
    # backward compatible default for the pixel backends
    assert cmj_ai.PoseResult(res.df, "sam3d", 0, None, 0.0).units == "px"


def _fake_depth_run(n, seen):
    xyz = _cam_scene(n=n)

    def fake_run(cmd, log_path):
        seen["cmd"] = list(cmd)
        out = Path(cmd[cmd.index("-o") + 1]) / "yolodepth3d_20261202_000000"
        out.mkdir(parents=True)
        cols = ["frame"] + [f"p{m}_{a}" for m in range(33) for a in "xyz"]
        data = np.column_stack([np.arange(n), xyz.reshape(n, -1)])
        pd.DataFrame(data, columns=pd.Index(cols)).to_csv(
            out / "v_yolodepth3d_cam.csv", index=False
        )
        return 0

    return fake_run


def test_pinhole_intrinsics_toml_round_trips_through_load_intrinsics_toml(tmp_path):
    from vaila.chessboard_calib import load_intrinsics_toml

    path = cmj_ai.write_pinhole_intrinsics_toml(
        tmp_path / "cam_intrinsics.toml", 1314.0, (273.4, 537.0), (638, 1072)
    )
    intr = load_intrinsics_toml(path)
    assert np.allclose(intr["K"], [[1314.0, 0, 273.4], [0, 1314.0, 537.0], [0, 0, 1]])
    assert np.all(intr["dist"] == 0)


def test_yolo3d_mono_pose_roi_with_principal_point_uses_intrinsics_toml(tmp_path, monkeypatch):
    from vaila.chessboard_calib import load_intrinsics_toml

    n, seen = 60, {}
    monkeypatch.setattr(cmj_ai, "_run_logged", _fake_depth_run(n, seen))
    monkeypatch.setattr(cmj_ai, "_video_info", lambda v: (n, 638, 1072, 119.88))

    class Calib:
        crop = None
        meters_per_pixel = 0.0022522

    pose = cmj_ai.empty_pose_frame(n)
    pose["nose_x"], pose["nose_y"] = 300.0, 100.0
    res = cmj_ai.yolo3d_mono_pose(
        tmp_path / "roi.mp4",
        tmp_path / "w",
        calib=Calib,
        pose_csv_px=pose,
        focal_px=1314.0,
        principal_px=(273.4, 537.0),
    )
    cmd = seen["cmd"]
    assert "--intrinsics-toml" in cmd and "--focal-px" not in cmd
    assert str(tmp_path / "roi.mp4") in cmd  # runs on the ROI video
    intr = load_intrinsics_toml(Path(cmd[cmd.index("--intrinsics-toml") + 1]))
    assert np.allclose(intr["K"], [[1314.0, 0, 273.4], [0, 1314.0, 537.0], [0, 0, 1]])
    # the pixels stay in ROI coordinates (no crop mapping without the full video)
    px = pd.read_csv(tmp_path / "w" / "roi_pose_full_px.csv")
    assert px["p0_x"].iloc[0] == pytest.approx(300.0)
    assert res.meta["principal_px"] == [273.4, 537.0] and res.meta["principal_source"] == "given"
    assert res.meta["focal_px"] == 1314.0 and res.meta["focal_source"] == "given"
    assert any("principal point (273.4, 537.0)" in note and "given" in note for note in res.notes)
    assert not any("principal point = ROI centre" in note for note in res.notes)


def test_yolo3d_mono_pose_roi_without_principal_point_keeps_the_roi_centre(tmp_path, monkeypatch):
    n, seen = 60, {}
    monkeypatch.setattr(cmj_ai, "_run_logged", _fake_depth_run(n, seen))
    monkeypatch.setattr(cmj_ai, "_video_info", lambda v: (n, 638, 1072, 119.88))
    res = cmj_ai.yolo3d_mono_pose(tmp_path / "roi.mp4", tmp_path / "w", calib=None, focal_px=1314.0)
    assert "--focal-px" in seen["cmd"] and "--intrinsics-toml" not in seen["cmd"]
    assert res.meta["principal_source"] == "ROI centre"
    assert res.meta["principal_px"] == [319.0, 536.0]


# ---------------------------------------------------------------- real data (GPU, opt-in)

DATA = Path(
    "/media/preto/Expansion/filipe/i9/saltoVertical/salto_vailacut_20261125_114115/"
    "cropped_resized_20261125_194652/test_new"
)


def _cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@pytest.mark.skipif(
    os.environ.get("VAILA_CMJ_AI_SLOW") != "1"
    or not (DATA / "mesquitaSalto.mp4").is_file()
    or not _cuda(),
    reason="real-data GPU test: needs VAILA_CMJ_AI_SLOW=1, CUDA and the jump videos",
)
def test_real_mesquita_chain(tmp_path):
    import subprocess

    roi = tmp_path / "mesquitaSalto_roi.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(DATA / "mesquitaSalto.mp4"),
            "-vf", "crop=637:1072:687:3,scale=638:1072", "-c:v", "libx264", "-crf", "12",
            "-preset", "fast", str(roi),
        ],
        check=True,
    )  # fmt: skip
    spot = (325.0, 940.0)
    sil, sam_dir = cmj_ai.sam3_silhouette(roi, tmp_path / "sil", spot_xy=spot)
    ev = cmj_ai.silhouette_foot_events(sil["bottom_row_px"].to_numpy(), 119.88)
    assert ev["takeoff_frame"] is not None
    assert 0.3 < ev["flight_time_s"] < 0.6
    pose = cmj_ai.sam3d_pose(roi, tmp_path / "sam3d", spot_xy=spot, sam_dir=sam_dir)
    assert pose.df.shape[0] == len(sil)
    assert pose.df["cg_y"].notna().mean() > 0.9
