"""Synthetic unit tests for vaila/anthropo_posture.py and postural screening integration."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from vaila import anthropo_geometry as geo
from vaila import anthropo_mesh as amesh
from vaila import anthropo_posture as apost
from vaila import anthropo_views as av
from vaila import anthropometry_photos as ap
from vaila import anthropometry_report as rep
from vaila import body_composition as bc


def _kps(**points: tuple[float, float]) -> np.ndarray:
    k = np.zeros((17, 3), dtype=np.float64)
    k[:, :2] = np.nan
    for name, (x, y) in points.items():
        k[geo.COCO[name]] = (x, y, 0.95)
    return k


def _rotate_kps(
    kps: np.ndarray, shape: tuple[int, int], angle_deg: float
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Simulate rigid camera roll by rotating 2D points around image centre."""
    h, w = shape[:2]
    cx, cy = w / 2.0, h / 2.0
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    out = kps.copy()
    valid = np.isfinite(out[:, 0]) & np.isfinite(out[:, 1])
    dx = out[valid, 0] - cx
    dy = out[valid, 1] - cy
    out[valid, 0] = cx + dx * c - dy * s
    out[valid, 1] = cy + dx * s + dy * c

    # A true vertical segment (0, -200) -> (0, +200) rotated into camera image frame
    p1 = (cx + 0.0 * c - (-200.0) * s, cy + 0.0 * s + (-200.0) * c)
    p2 = (cx + 0.0 * c - 200.0 * s, cy + 0.0 * s + 200.0 * c)
    return out, (p1[0], p1[1], p2[0], p2[1])


def _view_analysis(
    view: str,
    kps: np.ndarray,
    *,
    shape: tuple[int, int] = (1000, 600),
    mask: np.ndarray | None = None,
    px_per_cm: float = 5.0,
) -> av.ViewAnalysis:
    if mask is None:
        mask = np.zeros(shape, dtype=bool)
        mask[120:960, 240:360] = True
    return av.ViewAnalysis(
        view=view,
        path=Path(f"{view}.png"),
        image_shape=shape,
        mask=mask,
        keypoints=kps,
        scale=geo.RowScale(px_per_cm, 960.0, 0, 0.5, "test"),
    )


def _closed_box_mesh(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned closed cuboid triangle mesh (exact CoM = geometric midpoint)."""
    V = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    F = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return V, F


def _lateral_dorsal_mask(
    shape: tuple[int, int] = (1000, 600),
    *,
    dir_ap: int = 1,
    px_per_cm: float = 5.0,
    tki_depth_cm: float = 4.0,
    lli_depth_cm: float = 3.0,
    hair_bulge_cm: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic lateral silhouette mask + keypoints with known dorsal curve."""
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    x_spine_base = 280.0
    y_c7 = 225.0
    y_hip = 520.0
    y_sacrum = y_hip - 0.05 * (y_hip - y_c7)
    for y in range(130, 960):
        if y < y_c7:
            xb, xf = 270.0, 325.0
        elif y <= y_sacrum:
            t = (y_sacrum - y) / (y_sacrum - y_c7)  # 0 at sacrum -> 1 at C7
            # Lumbar anterior hollow around t=0.28, thoracic posterior hump around t=0.72
            dorsal_ap_cm = lli_depth_cm * math.exp(
                -(((t - 0.28) / 0.16) ** 2)
            ) - tki_depth_cm * math.exp(-(((t - 0.72) / 0.16) ** 2))
            if hair_bulge_cm > 0.0 and t >= 0.74:
                dorsal_ap_cm -= hair_bulge_cm
            xb = x_spine_base + dir_ap * dorsal_ap_cm * px_per_cm
            xf = x_spine_base + dir_ap * 24.0 * px_per_cm
        else:
            xb = x_spine_base - dir_ap * 10.0
            xf = x_spine_base + dir_ap * 20.0 * px_per_cm
        x_lo, x_hi = int(round(min(xb, xf))), int(round(max(xb, xf)))
        mask[y, max(0, x_lo) : min(w, x_hi)] = True

    def x_of(ap_px: float) -> float:
        return x_spine_base + dir_ap * ap_px

    kps = _kps(
        nose=(x_of(40), 160),
        left_ear=(x_of(10), 160),
        right_ear=(x_of(10), 160),
        left_shoulder=(x_of(20), 250),
        right_shoulder=(x_of(20), 250),
        left_elbow=(x_of(22), 380),
        right_elbow=(x_of(22), 380),
        left_wrist=(x_of(24), 480),
        right_wrist=(x_of(24), 480),
        left_hip=(x_of(15), y_hip),
        right_hip=(x_of(15), y_hip),
        left_knee=(x_of(18), 735),
        right_knee=(x_of(18), 735),
        left_ankle=(x_of(0), 950),
        right_ankle=(x_of(0), 950),
    )
    return mask, kps


def test_frontal_posterior_and_sagittal_sign_conventions():
    # Frontal: anatomical Left is at larger x (+x). Left ear higher (y=130 vs 150),
    # left shoulder lower (y=245 vs 225), left hip higher (y=510 vs 530),
    # mid-shoulder shifted toward Left vs mid-hip (+10 px = +2 cm).
    # Left knee valgus (shifted medially toward x=300), Right knee varus (shifted laterally toward x=240).
    k_front = _kps(
        nose=(300, 140),
        left_ear=(340, 130),
        right_ear=(260, 150),
        left_shoulder=(360, 245),
        right_shoulder=(260, 225),
        left_elbow=(362, 360),
        right_elbow=(258, 360),
        left_hip=(330, 510),
        right_hip=(270, 530),
        left_knee=(305, 730),  # medial displacement relative to (330 -> 330)
        right_knee=(250, 730),  # lateral displacement relative to (270 -> 270)
        left_ankle=(330, 950),
        right_ankle=(270, 950),
    )
    a_front = _view_analysis("frontal", k_front)
    post = apost.analyze_posture({"frontal": a_front})
    by_id = {m["id"]: m for m in post["metrics"]}

    assert by_id["head_tilt_deg"]["value"] > 0
    assert by_id["shoulder_level_deg"]["value"] < 0
    assert by_id["shoulder_diff_cm"]["value"] == pytest.approx(-4.0, abs=0.05)
    assert by_id["pelvic_obliquity_deg"]["value"] > 0
    assert by_id["hip_diff_cm"]["value"] == pytest.approx(+4.0, abs=0.05)
    assert by_id["trunk_lateral_shift_cm"]["value"] == pytest.approx(+2.0, abs=0.05)
    assert by_id["knee_fppa_l_deg"]["value"] > 5.0  # medial -> positive
    assert by_id["knee_fppa_r_deg"]["value"] < -4.0  # lateral -> negative
    assert post["a_pose_detected"] is False  # relaxed arms (< 20 deg)

    # Posterior view mirrors image x (anatomical Left has SMALLER x), signs must match frontal!
    k_post = _kps(
        left_ear=(260, 130),
        right_ear=(340, 150),
        left_shoulder=(250, 220),  # left higher (y=220 vs 240)
        right_shoulder=(350, 240),
        left_hip=(270, 515),  # left higher
        right_hip=(330, 535),
        left_knee=(270, 730),
        right_knee=(330, 730),
        left_ankle=(270, 950),
        right_ankle=(330, 950),
    )
    apost.analyze_posture({"posterior": _view_analysis("posterior", k_post)})
    # Run via internal helper directly since frontal is absent
    cal_b = apost._make_cal_view("posterior", _view_analysis("posterior", k_post), None)
    b_metrics, _ = apost._analyze_frontal_views(cal_b, None)
    # Use view_sign=-1 directly on posterior
    res_sh = apost._frontal_pair_tilt(cal_b, "left_shoulder", "right_shoulder", view_sign=-1)
    assert res_sh is not None
    assert res_sh[0].value > 0 and res_sh[1].value == pytest.approx(+4.0, abs=0.05)
    assert b_metrics

    # Sagittal facing-left (lateral_left, nose left of ear) & facing-right (lateral_right, nose right of ear)
    m_l, k_l = _lateral_dorsal_mask(dir_ap=-1)
    # Shift knee anterior (+x_ap = smaller x for dir_ap=-1) -> flexion (+deg)
    k_l_flex = k_l.copy()
    k_l_flex[geo.COCO["left_knee"], 0] -= 20.0
    a_l = _view_analysis("lateral_left", k_l_flex, mask=m_l)

    m_r, k_r = _lateral_dorsal_mask(dir_ap=+1)
    # Shift knee posterior (-x_ap = smaller x for dir_ap=+1) -> recurvatum (-deg)
    k_r_rec = k_r.copy()
    k_r_rec[geo.COCO["right_knee"], 0] -= 20.0
    a_r = _view_analysis("lateral_right", k_r_rec, mask=m_r)

    p_sag = apost.analyze_posture({"frontal": a_front, "lateral_left": a_l, "lateral_right": a_r})
    s_id = {m["id"]: m for m in p_sag["metrics"]}
    assert p_sag["sagittal_facing"]["lateral_left"]["dir_ap"] == -1
    assert p_sag["sagittal_facing"]["lateral_right"]["dir_ap"] == +1
    assert s_id["head_protraction_deg"]["value"] < 0  # ear posterior to shoulder in helper
    assert s_id["plumb_shoulder_ap_cm"]["value"] == pytest.approx(
        +4.0, abs=0.05
    )  # +20 px = +4 cm anterior
    assert s_id["knee_sagittal_l_deg"]["value"] > 8.0  # genu flexum > 0
    assert s_id["knee_sagittal_r_deg"]["value"] < -4.0  # genu recurvatum < 0


def test_camera_roll_invariance_and_vertical_calibration_recovery():
    k_true = _kps(
        left_ear=(340, 150),
        right_ear=(260, 150),
        left_shoulder=(355, 220),  # +20 px higher = ~10.3 deg left higher
        right_shoulder=(245, 240),
        left_hip=(335, 530),  # -10 px lower = ~-8.1 deg left lower
        right_hip=(265, 520),
        left_knee=(312, 740),
        right_knee=(265, 740),
        left_ankle=(330, 950),
        right_ankle=(270, 950),
    )
    a_true = _view_analysis("frontal", k_true)
    p_true = apost.analyze_posture({"frontal": a_true})
    t_id = {m["id"]: m for m in p_true["metrics"]}

    assert "vertical_uncalibrated" in t_id["shoulder_level_deg"]["flags"]
    assert "vertical_uncalibrated" not in t_id["shoulder_vs_pelvis_deg"]["flags"]
    assert "vertical_uncalibrated" not in t_id["knee_fppa_l_deg"]["flags"]

    # Rigid camera roll of +7.5 deg without vertical reference
    k_rot, vseg = _rotate_kps(k_true, (1000, 600), 7.5)
    a_rot = _view_analysis("frontal", k_rot)
    p_rot_uncal = apost.analyze_posture({"frontal": a_rot})
    ru_id = {m["id"]: m for m in p_rot_uncal["metrics"]}

    # Roll-invariant metrics remain identical to machine precision!
    for mid in ("shoulder_vs_pelvis_deg", "knee_fppa_l_deg", "knee_fppa_r_deg"):
        assert ru_id[mid]["value"] == pytest.approx(t_id[mid]["value"], abs=1e-6)
        assert "vertical_uncalibrated" not in ru_id[mid]["flags"]

    # Absolute metrics shift by the uncalibrated camera roll (~7.5 deg)
    assert abs(ru_id["shoulder_level_deg"]["value"] - t_id["shoulder_level_deg"]["value"]) > 6.5

    # Supplying the vertical reference recovers the exact unrotated angles and drops the flag
    p_rot_cal = apost.analyze_posture({"frontal": a_rot}, vertical_references=[("frontal", *vseg)])
    rc_id = {m["id"]: m for m in p_rot_cal["metrics"]}
    assert p_rot_cal["vertical_calibrated"] is True
    for mid in (
        "head_tilt_deg",
        "shoulder_level_deg",
        "pelvic_obliquity_deg",
        "trunk_lateral_lean_deg",
    ):
        assert rc_id[mid]["value"] == pytest.approx(t_id[mid]["value"], abs=0.05)
        assert "vertical_uncalibrated" not in rc_id[mid]["flags"]

    # Also test sagittal knee roll invariance + plumb recovery under -6.0 deg roll
    m_l, k_l = _lateral_dorsal_mask(dir_ap=-1)
    k_l_flex = k_l.copy()
    k_l_flex[geo.COCO["left_knee"], 0] -= 18.0
    p_sag_0 = apost.analyze_posture(
        {"frontal": a_true, "lateral_left": _view_analysis("lateral_left", k_l_flex, mask=m_l)}
    )
    k_l_rot, vseg_l = _rotate_kps(k_l_flex, (1000, 600), -6.0)
    p_sag_rot = apost.analyze_posture(
        {"frontal": a_true, "lateral_left": _view_analysis("lateral_left", k_l_rot, mask=m_l)},
        vertical_references=[("lateral_left", *vseg_l)],
    )
    assert {m["id"]: m for m in p_sag_rot["metrics"]}["knee_sagittal_l_deg"][
        "value"
    ] == pytest.approx(
        {m["id"]: m for m in p_sag_0["metrics"]}["knee_sagittal_l_deg"]["value"], abs=0.05
    )
    assert {m["id"]: m for m in p_sag_rot["metrics"]}["plumb_shoulder_ap_cm"][
        "value"
    ] == pytest.approx(
        {m["id"]: m for m in p_sag_0["metrics"]}["plumb_shoulder_ap_cm"]["value"], abs=0.05
    )


def test_a_pose_abduction_and_frontal_relaxed_and_dorsal_flags():
    # A-pose frontal (arms abducted ~35 deg)
    k_apose = _kps(
        left_ear=(340, 150),
        right_ear=(260, 150),
        left_shoulder=(350, 230),
        right_shoulder=(250, 230),
        left_elbow=(425, 340),
        right_elbow=(175, 340),
        left_hip=(330, 520),
        right_hip=(270, 520),
        left_knee=(330, 740),
        right_knee=(270, 740),
        left_ankle=(330, 950),
        right_ankle=(270, 950),
    )
    p_a = apost.analyze_posture({"frontal": _view_analysis("frontal", k_apose)})
    a_id = {m["id"]: m for m in p_a["metrics"]}
    assert p_a["a_pose_detected"] is True
    assert p_a["frontal_source"] == "frontal"
    assert "a_pose_abduction" in a_id["shoulder_level_deg"]["flags"]
    assert "a_pose_abduction" in a_id["shoulder_diff_cm"]["flags"]
    assert a_id["shoulder_level_deg"]["confidence"] == "low"

    # With frontal_relaxed (arms hanging at sides < 20 deg): flag disappears!
    k_rel = k_apose.copy()
    k_rel[geo.COCO["left_elbow"], :2] = (356, 360)
    k_rel[geo.COCO["right_elbow"], :2] = (244, 360)
    p_rel = apost.analyze_posture(
        {"frontal": _view_analysis("frontal", k_apose)},
        frontal_relaxed=_view_analysis("frontal", k_rel),
    )
    r_id = {m["id"]: m for m in p_rel["metrics"]}
    assert p_rel["frontal_source"] == "frontal_relaxed"
    assert p_rel["a_pose_detected"] is False
    assert "a_pose_abduction" not in r_id["shoulder_level_deg"]["flags"]

    # Loose clothing/hair on dorsal profile lowers TKI/LLI confidence to low
    m_hair, k_hair = _lateral_dorsal_mask(dir_ap=+1, hair_bulge_cm=6.0)
    V_mesh, F_mesh = _closed_box_mesh(-12.0, 12.0, 0.0, 170.0, -5.0, 10.0)
    K_mesh = np.zeros((70, 3), dtype=np.float64)
    K_mesh[geo.MHR["left_hip"]] = (9.0, 85.0, 2.0)
    K_mesh[geo.MHR["right_hip"]] = (-9.0, 85.0, 2.0)
    K_mesh[geo.MHR["left_shoulder"]] = (15.0, 130.0, 2.0)
    K_mesh[geo.MHR["right_shoulder"]] = (-15.0, 130.0, 2.0)
    K_mesh[geo.MHR["neck"]] = (0.0, 136.0, 2.0)
    K_mesh[geo.MHR["nose"]] = (0.0, 155.0, 10.0)
    K_mesh[geo.MHR["left_ear"]] = (7.0, 155.0, 0.0)
    K_mesh[geo.MHR["right_ear"]] = (-7.0, 155.0, 0.0)
    K_mesh[geo.MHR["left_ankle"]] = (10.0, 5.0, 0.0)
    K_mesh[geo.MHR["right_ankle"]] = (-10.0, 5.0, 0.0)

    p_hair = apost.analyze_posture(
        {
            "frontal": _view_analysis("frontal", k_rel),
            "lateral_right": _view_analysis("lateral_right", k_hair, mask=m_hair),
        },
        standing_vertices_cm=V_mesh,
        faces=F_mesh,
        standing_kps_cm=K_mesh,
        refine_info={"accepted": False, "reason": "body volume +18%"},
    )
    h_id = {m["id"]: m for m in p_hair["metrics"]}
    assert "loose_clothing_or_hair_dorsum" in h_id["thoracic_kyphosis_index"]["flags"]
    assert h_id["thoracic_kyphosis_index"]["confidence"] == "low"


def test_discover_views_separates_relaxed_frontal(tmp_path):
    for name in (
        "01_frontal_relaxed.png",
        "02_frontal.png",
        "03_lateral_left.png",
        "frente_relaxada.jpg",
    ):
        (tmp_path / name).write_bytes(b"")
    found = av.discover_views(tmp_path)
    assert found["frontal"].name == "02_frontal.png"
    assert found["lateral_left"].name == "03_lateral_left.png"
    assert av.view_of_filename("01_frontal_relaxed.png") is None
    assert av.view_of_filename("frente_relaxada.jpg") is None
    rel = av.discover_relaxed_frontal(tmp_path)
    assert rel is not None and rel.name == "01_frontal_relaxed.png"


def test_static_3d_com_to_bos_projection_and_mesh_none_omission():
    # Box standing mesh centred at (X=+1, Y=85, Z=+3), BoS at (X in [-10, +10], Z in [-5, +15])
    # Wait: centroid of X in [-10,10], Z in [-5,15] is (0, 5)
    # Add plantar foot ring vs skewed top mass so CoM can be strictly inside or outside BoS
    V, F = _closed_box_mesh(-10.0, 10.0, 0.0, 170.0, -5.0, 15.0)
    # CoM = (0.0, 85.0, 5.0), BoS centroid = (0.0, 5.0) -> offset (0, 0), within_bos=True!
    metrics_in, summary_in = apost.analyze_com_to_bos(V, F)
    m_map = {m.id: m for m in metrics_in}
    assert m_map["com_bos_ap_cm"].value == pytest.approx(0.0, abs=1e-6)
    assert m_map["com_bos_ml_cm"].value == pytest.approx(0.0, abs=1e-6)
    assert m_map["com_within_bos"].value is True
    assert summary_in["boundary_margin_cm"] == pytest.approx(10.0, abs=0.1)

    # Shift top of mesh strictly forward (shear vertices in +Z proportional to Y) so CoM leaves BoS (+Z > 15)
    V_lean = V.copy()
    V_lean[V_lean[:, 1] > 1.0, 2] += 30.0  # base stays [-5, 15], top at [25, 45], CoM_Z = +20 > 15!
    metrics_out, summary_out = apost.analyze_com_to_bos(V_lean, F)
    mo_map = {m.id: m for m in metrics_out}
    assert mo_map["com_within_bos"].value is False
    assert mo_map["com_bos_ap_cm"].value == pytest.approx(+15.0, abs=0.2)
    assert summary_out["boundary_margin_cm"] == pytest.approx(-5.0, abs=0.2)

    # When standing_vertices_cm is None (mesh="none"), 3D static metrics are omitted
    k_front = _kps(
        left_shoulder=(350, 230),
        right_shoulder=(250, 230),
        left_hip=(330, 520),
        right_hip=(270, 520),
        left_ankle=(330, 950),
        right_ankle=(270, 950),
    )
    post_nomesh = apost.analyze_posture({"frontal": _view_analysis("frontal", k_front)})
    ids = {m["id"] for m in post_nomesh["metrics"]}
    assert not (ids & {"com_bos_ap_cm", "com_bos_ml_cm", "com_within_bos"})
    assert post_nomesh["com_bos"] is None


def test_posture_overlays_csv_and_html_report_terminology(tmp_path):
    out = tmp_path / "processed_anthropometry_20261209_120000"
    (out / "mesh").mkdir(parents=True)
    (out / "views").mkdir()

    k_front = _kps(
        left_ear=(340, 150),
        right_ear=(260, 150),
        left_shoulder=(350, 228),
        right_shoulder=(250, 232),
        left_elbow=(358, 360),
        right_elbow=(242, 360),
        left_hip=(330, 520),
        right_hip=(270, 520),
        left_knee=(325, 740),
        right_knee=(275, 740),
        left_ankle=(330, 950),
        right_ankle=(270, 950),
    )
    m_lat, k_lat = _lateral_dorsal_mask(dir_ap=+1)
    a_f = _view_analysis("frontal", k_front)
    a_l = _view_analysis("lateral_right", k_lat, mask=m_lat)
    V, F = _closed_box_mesh(-10.0, 10.0, 0.0, 170.0, -5.0, 15.0)
    post = apost.analyze_posture(
        {"frontal": a_f, "lateral_right": a_l}, standing_vertices_cm=V, faces=F
    )

    img = np.full((1000, 600, 3), 240, dtype=np.uint8)
    ov_f = apost.draw_posture_frontal_overlay(img, a_f, post)
    ov_l = apost.draw_posture_lateral_overlay({"lateral_right": img}, {"lateral_right": a_l}, post)
    assert ov_f.shape == img.shape
    assert ov_l is not None and ov_l.shape == img.shape
    cv2.imwrite(str(out / "overlay_posture_frontal.png"), ov_f)
    cv2.imwrite(str(out / "overlay_posture_lateral.png"), ov_l)
    apost.write_posture_csv(out / "posture.csv", post)
    with open(out / "posture.csv", newline="", encoding="utf-8") as fh:
        csv_ids = {row["id"] for row in csv.DictReader(fh)}
    assert {"shoulder_vs_pelvis_deg", "thoracic_kyphosis_index", "com_within_bos"} <= csv_ids
    # Excluded unreliable variables must never appear as posture metrics
    for bad in ("cobb", "asis", "eias", "rearfoot", "retrope"):
        assert not any(bad in mid for mid in csv_ids)

    subject = bc.SubjectInfo("female", 27, 61.7, 160.0, "P001")
    inputs = {"waist_circ_who": bc.MeasureInput(72.0, 1.0, "high")}
    comp = bc.estimate_composition(subject, inputs).to_dict()
    result = {
        "schema": ap.SCHEMA,
        "vaila_version": "0.4.19",
        "created": "2026-12-09T12:00:00-03:00",
        "subject": subject.to_dict(),
        "config": {"focal_px": 2200.0, "focal_source": "default_diagonal_guess"},
        "quality": {"overall": "pass", "views": {}},
        "scale": {"stature_estimates_cm": {"input": 160.0}, "scale_error_pct": {}},
        "measurements": [
            ap.Measurement("stature", 160.0, 0.0, "high", "input_anchor").to_dict(),
            ap.Measurement("waist_circ_who", 72.0, 1.0, "high", "mesh_slice").to_dict(),
        ],
        "indices": comp["indices"],
        "body_composition": {
            "equations_version": comp["equations_version"],
            "estimates": comp["estimates"],
            "ensemble": comp["ensemble"],
            "equations": bc.equations_table(),
        },
        "posture": post,
        "validation": None,
        "warnings": [],
    }
    (out / "anthropometry_result.json").write_text(json.dumps(result), encoding="utf-8")
    amesh.write_obj(out / "mesh" / "fused_neutral.obj", V, F)
    amesh.write_obj(out / "mesh" / "fused_standing.obj", V, F)

    written = rep.build_reports(out)
    pt = written["report_pt"].read_text(encoding="utf-8")
    en = written["report_en"].read_text(encoding="utf-8")
    assert "Alinhamento Postural (Triagem Fotogramétrica)" in pt
    assert "Postural Alignment (Photogrammetric Screening)" in en
    assert "Static 3D CoM-to-BoS Projection (static balance proxy)" in en
    assert "Projeção Estática 3D CoM-BoS (proxy estático de equilíbrio)" in pt
    assert 'id="posture"' in pt and 'id="posture"' in en
    assert ">None<" not in pt and ">nan<" not in pt


def test_cli_frontal_relaxed_and_vertical_reference_round_trip(tmp_path):
    f_apose = tmp_path / "frontal.png"
    f_lat = tmp_path / "lateral_left.png"
    f_rel = tmp_path / "frontal_relaxed.png"
    for p in (f_apose, f_lat, f_rel):
        p.write_bytes(b"png")
    args = ap.build_parser().parse_args(
        [
            "--input-dir",
            str(tmp_path),
            "--height-cm",
            "160",
            "--mass-kg",
            "61.7",
            "--age",
            "27",
            "--sex",
            "female",
            "--vertical-reference",
            "frontal:100,40,105,840",
            "--vertical-reference",
            "lateral_left:120,50,120,850",
        ]
    )
    cfg = ap.config_from_args(args)
    assert cfg.frontal_relaxed == f_rel
    assert cfg.inputs["frontal"] == f_apose
    assert len(cfg.vertical_references) == 2

    import toml

    toml_path = tmp_path / "run_config.toml"
    toml_path.write_text(toml.dumps(cfg.to_toml_dict()), encoding="utf-8")
    args2 = ap.build_parser().parse_args(["--config", str(toml_path)])
    cfg2 = ap.config_from_args(args2)
    assert cfg2.frontal_relaxed == f_rel
    assert cfg2.vertical_references == cfg.vertical_references
    cmd_str = " ".join(ap.cli_command(cfg2))
    assert "--frontal-relaxed" in cmd_str and "--vertical-reference" in cmd_str
