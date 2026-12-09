"""Tests of vaila/anthropo_views.py with fake YOLO models (no weights, no GPU)."""

import math
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from vaila import anthropo_geometry as geo
from vaila import anthropo_views as av


class _Seq:
    def __init__(self, data):
        self.data = np.asarray(data)

    def __len__(self):
        return len(self.data)


class FakeSeg:
    """Every connected non-white blob is one person (largest first)."""

    def __init__(self, masks):
        self.masks = masks

    def predict(self, image, **_kw):
        return [
            SimpleNamespace(
                masks=_Seq(self.masks), boxes=SimpleNamespace(conf=np.full(len(self.masks), 0.9))
            )
        ]


class FakePose:
    def __init__(self, kps):
        self.kps = kps

    def predict(self, image, **_kw):
        return [SimpleNamespace(keypoints=_Seq(self.kps[None]))]


class FakeDepth:
    def __init__(self, depth):
        self.depth = depth

    def predict(self, image, **_kw):
        return [SimpleNamespace(depth=SimpleNamespace(data=self.depth))]


def _kps(**points):
    k = np.zeros((17, 3))
    k[:, :2] = np.nan
    for name, (x, y) in points.items():
        k[geo.COCO[name]] = (x, y, 0.95)
    return k


FRONT_KPS = _kps(
    nose=(300, 150),
    left_ear=(340, 150),
    right_ear=(260, 150),
    left_shoulder=(350, 230),
    right_shoulder=(250, 230),
    left_elbow=(387, 360),
    right_elbow=(212, 360),
    left_wrist=(387, 490),
    right_wrist=(212, 490),
    left_hip=(330, 520),
    right_hip=(270, 520),
    left_knee=(328, 740),
    right_knee=(272, 740),
    left_ankle=(328, 950),
    right_ankle=(272, 950),
)


def _front_mask(h=1000, w=600, top=105):
    m = np.zeros((h, w), bool)
    yy, xx = np.mgrid[0:h, 0:w]
    m |= (xx - 300) ** 2 + (yy - (top + 45)) ** 2 <= 45**2
    m[190:222, 285:315] = True
    m[220:520, 240:360] = True
    m[225:500, 375:400] = True
    m[225:500, 200:225] = True
    m[520:975, 250:295] = True
    m[520:975, 305:350] = True
    m[518:560, 250:350] = True
    return m


def _analysis(mask, kps, view="frontal", depth=None):
    ys, xs = np.nonzero(mask)
    a = av.ViewAnalysis(
        view=view,
        path=Path(f"{view}.png"),
        image_shape=mask.shape,
        mask=mask,
        keypoints=kps,
        depth=depth,
        bbox=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
        sharpness=500.0,
    )
    return a


def test_view_names_in_english_and_portuguese():
    cases = {
        "frontal.png": "frontal",
        "P01_frente.jpg": "frontal",
        "lateral_left.png": "lateral_left",
        "lado_esq.jpeg": "lateral_left",
        "lateral-direita.png": "lateral_right",
        "P01_right.png": "lateral_right",
        "costas.png": "posterior",
        "back.JPG": "posterior",
        "notes.png": None,
    }
    for name, view in cases.items():
        assert av.view_of_filename(name) == view, name


def test_discover_views_picks_images_only(tmp_path):
    for name in ("frontal.png", "lado_esq.jpg", "costas.jpeg", "frontal.txt", "lateral_right.webp"):
        (tmp_path / name).write_bytes(b"x")
    found = av.discover_views(tmp_path)
    assert set(found) == {"frontal", "lateral_left", "lateral_right", "posterior"}
    assert found["frontal"].suffix == ".png"


def test_read_image_errors_are_clear(tmp_path):
    with pytest.raises(FileNotFoundError):
        av.read_image(tmp_path / "missing.png")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="readable"):
        av.read_image(bad)


def test_filter_person_depth_drops_edges_and_outliers():
    mask = np.zeros((100, 100), bool)
    mask[20:80, 20:80] = True
    depth = np.full((100, 100), 4.0, np.float32)
    depth[mask] = 2.0
    depth[50, 50] = 9.0  # spike
    out, stats = av.filter_person_depth(depth, mask, erode_px=3)
    assert stats["median_m"] == pytest.approx(2.0)
    assert np.isnan(out[50, 50]) and np.isnan(out[20, 20]) and out[40, 40] == pytest.approx(2.0)
    assert stats["background_median_m"] == pytest.approx(4.0)


def test_analyze_view_with_fake_models_and_basic_checks():
    mask = _front_mask()
    image = np.where(mask[..., None], 80, 255).astype(np.uint8).repeat(3, axis=2)
    depth = np.where(mask, 2.5, 4.0).astype(np.float32)
    models = av.PerceptionModels(FakeDepth(depth), FakeSeg([mask]), FakePose(FRONT_KPS), "cpu", {})
    a = av.analyze_view(image, "frontal", models, mask_refine="none")
    assert a.status == "pass", [c.to_dict() for c in a.checks if c.status != "pass"]
    assert a.person_height_px == 975 - 105 - 1
    assert a.depth_stats["median_m"] == pytest.approx(2.5)
    assert {c.id for c in a.checks} >= {"single_person", "full_body_visible", "arms_separation"}


def test_two_large_people_warn_and_the_central_one_is_used():
    mask = _front_mask()
    other = np.zeros_like(mask)
    other[300:900, 10:120] = True  # a person at the edge, 2/3 as large
    image = np.full((*mask.shape, 3), 255, np.uint8)
    models = av.PerceptionModels(
        FakeDepth(np.full(mask.shape, 3.0, np.float32)),
        FakeSeg([other, mask]),
        FakePose(FRONT_KPS),
        "cpu",
        {},
    )
    a = av.analyze_view(image, "frontal", models, mask_refine="none")
    assert np.array_equal(a.mask, mask)
    check = a.check("single_person")
    assert check is not None and check.status == "warn"


def test_no_person_fails():
    image = np.full((100, 100, 3), 255, np.uint8)
    models = av.PerceptionModels(
        FakeDepth(np.ones((100, 100))), FakeSeg([]), FakePose(FRONT_KPS), "cpu", {}
    )
    a = av.analyze_view(image, "frontal", models)
    check = a.check("single_person")
    assert a.status == "fail" and check is not None and check.status == "fail"


def test_full_body_rules():
    assert av.check_full_body(_analysis(_front_mask(), FRONT_KPS)).status == "pass"
    head_cut = _front_mask(top=-20)
    assert av.check_full_body(_analysis(head_cut, FRONT_KPS)).status == "fail"
    feet = _front_mask()
    feet[975:1000, 250:350] = True  # feet reach the bottom, ankles well above it
    assert av.check_full_body(_analysis(feet, FRONT_KPS)).status == "warn"
    low_ankles = FRONT_KPS.copy()
    low_ankles[geo.COCO["left_ankle"], 1] = 995
    low_ankles[geo.COCO["right_ankle"], 1] = 995
    assert av.check_full_body(_analysis(feet, low_ankles)).status == "fail"


def test_posture_checks():
    kps = FRONT_KPS.copy()
    kps[geo.COCO["left_ankle"], 1] = 880  # foot lifted
    a = _analysis(_front_mask(), kps)
    assert av.check_feet_planted(a).status == "warn"
    bent = FRONT_KPS.copy()
    bent[geo.COCO["left_knee"], 0] = 420  # knee far forward
    assert av.check_knees(_analysis(_front_mask(), bent)).status == "warn"
    missing = FRONT_KPS.copy()
    missing[geo.COCO["left_hip"], 2] = 0.1
    assert av.check_keypoints(_analysis(_front_mask(), missing)).status == "fail"
    small = _analysis(_front_mask(), FRONT_KPS)
    small.bbox = (0, 0, 10, 250)
    assert av.check_person_scale(small).status == "fail"


def test_arms_touching_the_trunk_warn():
    a = _analysis(_front_mask(), FRONT_KPS)
    assert av.check_arms_separation(a).status == "pass"
    touching = _front_mask()
    touching[225:500, 225:240] = True
    touching[225:500, 360:375] = True
    assert av.check_arms_separation(_analysis(touching, FRONT_KPS)).status == "warn"
    xs = av.arm_axis_x(a, 400)
    assert sorted(round(x) for x in xs) == [212, 387]


def test_yaw_from_depth_asymmetry():
    mask = _front_mask()
    f = 1000.0
    depth = np.full(mask.shape, 2.5, np.float32)
    depth[:, 300:] = 2.6  # subject's left side (image right) 10 cm further
    a = _analysis(mask, FRONT_KPS, depth=depth)
    yaw = av.yaw_from_depth(a, f)
    # Mean of the shoulder pair (100 px apart) and the hip pair (60 px apart).
    expected = np.mean([math.degrees(math.atan2(0.1, dx * 2.55 / f)) for dx in (100, 60)])
    assert yaw == pytest.approx(expected, rel=0.05)
    assert av.yaw_check(yaw, "test").status == "fail"
    assert av.yaw_check(5.0, "test").status == "pass"
    assert av.yaw_check(-15.0, "test").status == "warn"
    assert av.angle_difference(-170, 175) == pytest.approx(15)
    assert av.angle_difference(176.9, 180) == pytest.approx(-3.1)


def test_lateral_yaw_from_shoulder_overlap():
    kps = FRONT_KPS.copy()
    kps[geo.COCO["left_shoulder"], 0] = 305
    kps[geo.COCO["right_shoulder"], 0] = 300
    a = _analysis(_front_mask(), kps, view="lateral_left")
    assert av.yaw_from_side_keypoints(a, 100.0) == pytest.approx(math.degrees(math.asin(0.05)))


def test_depth_stature_consistency():
    a = _analysis(_front_mask(), FRONT_KPS)
    a.depth_stats = {"median_m": 2.0}
    est = av.depth_stature_cm(a, 1000.0)
    assert est is not None
    assert est == pytest.approx(2.0 * a.person_height_px / 1000 * 100)
    assert av.depth_consistency_check(est, est).status == "pass"
    assert av.depth_consistency_check(est, est * 1.5).status == "warn"


def test_grabcut_refinement_tightens_a_loose_mask():
    import cv2

    mask = _front_mask()
    image = np.full((*mask.shape, 3), 230, np.uint8)
    image[mask] = (40, 60, 120)
    loose = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    refined, change = av.refine_mask_grabcut(image, loose)
    assert 0 < change < av.GRABCUT_MAX_AREA_CHANGE
    assert (refined ^ mask).sum() < 0.3 * (loose ^ mask).sum()


def test_calibrate_depth_model_calls_ultralytics(tmp_path):
    yaml_file = tmp_path / "calib.yaml"
    yaml_file.write_text("path: .\nval: images\n")
    model = mock.Mock()
    model.calibrate.return_value = None
    info = av.calibrate_depth_model(model, yaml_file, imgsz=768, save_to=tmp_path / "cal.pt")
    model.calibrate.assert_called_once_with(data=str(yaml_file), imgsz=768)
    model.save.assert_called_once_with(str(tmp_path / "cal.pt"))
    assert info["mode"] == "calib_yaml"
    with pytest.raises(FileNotFoundError):
        av.calibrate_depth_model(model, tmp_path / "nope.yaml")


def test_grabcut_preserves_narrow_gap_between_limbs():
    import cv2

    mask = np.zeros((200, 200), bool)
    mask[40:160, 60:95] = True  # left limb
    mask[40:160, 103:138] = True  # right limb separated by an 8 px background gap
    image = np.full((200, 200, 3), 60, np.uint8)
    # Slightly darker background inside gap, but still close in intensity to test anti-bridging
    image[mask] = (80, 90, 100)
    refined, _change = av.refine_mask_grabcut(image, mask, band_px=10, iterations=2)
    assert not np.any(refined[60:140, 97:101])
    assert cv2.connectedComponents(refined.astype(np.uint8))[0] >= 3
