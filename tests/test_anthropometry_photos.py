"""Tests of vaila/anthropometry_photos.py: CLI, config, fusion rules and a full run on
synthetic photos with fake YOLO models (no weights, no GPU, no 3D mesh)."""

import json
import math
import shlex
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from vaila import anthropo_geometry as geo
from vaila import anthropo_views as av
from vaila import anthropometry_photos as ap
from vaila import body_composition as bc

H, W = 1000, 600


def _kps(**points):
    k = np.zeros((17, 3))
    k[:, :2] = np.nan
    for name, (x, y) in points.items():
        k[geo.COCO[name]] = (x, y, 0.95)
    return k


def _front(mirror=False, top=105):
    m = np.zeros((H, W), bool)
    yy, xx = np.mgrid[0:H, 0:W]
    m |= (xx - 300) ** 2 + (yy - (top + 45)) ** 2 <= 45**2
    m[190:222, 285:315] = True
    m[220:520, 240:360] = True
    m[225:500, 375:400] = True
    m[225:500, 200:225] = True
    m[518:560, 250:350] = True
    m[520:975, 250:295] = True
    m[520:975, 305:350] = True
    kp = {
        "nose": (300, 150),
        "left_ear": (340, 150),
        "right_ear": (260, 150),
        "left_shoulder": (350, 230),
        "right_shoulder": (250, 230),
        "left_elbow": (387, 360),
        "right_elbow": (212, 360),
        "left_wrist": (387, 490),
        "right_wrist": (212, 490),
        "left_hip": (330, 520),
        "right_hip": (270, 520),
        "left_knee": (328, 740),
        "right_knee": (272, 740),
        "left_ankle": (328, 950),
        "right_ankle": (272, 950),
    }
    if mirror:
        kp = {k: (W - x, y) for k, (x, y) in kp.items()}
    return m, _kps(**kp)


def _lateral():
    m = np.zeros((H, W), bool)
    yy, xx = np.mgrid[0:H, 0:W]
    m |= (xx - 300) ** 2 + (yy - 150) ** 2 <= 45**2
    m[190:222, 290:315] = True
    m[220:560, 255:345] = True  # trunk depth 90 px = 18 cm
    m[560:975, 270:330] = True
    kp = _kps(
        nose=(258, 150),
        left_ear=(305, 150),
        left_shoulder=(300, 230),
        left_elbow=(300, 360),
        left_wrist=(300, 490),
        left_hip=(300, 520),
        right_hip=(300, 520),
        left_knee=(300, 740),
        right_knee=(300, 740),
        left_ankle=(300, 950),
        right_ankle=(300, 950),
    )
    kp[geo.COCO["right_shoulder"]] = (300, 230, 0.4)
    return m, kp


class _Seq:
    def __init__(self, data):
        self.data = np.asarray(data)

    def __len__(self):
        return len(self.data)


class FakeModels:
    """Seg = non-white pixels; pose = keypoints stored per image; depth = person 2.5 m."""

    def __init__(self):
        self.kps = {}

    def register(self, image, kps):
        self.kps[int(image.sum())] = kps

    def models(self):
        outer = self

        class Seg:
            def predict(self, image, **_kw):
                m = np.any(image < 250, axis=2)
                return [
                    SimpleNamespace(masks=_Seq([m]), boxes=SimpleNamespace(conf=np.array([0.95])))
                ]

        class Pose:
            def predict(self, image, **_kw):
                return [SimpleNamespace(keypoints=_Seq(outer.kps[int(image.sum())][None]))]

        class Depth:
            def predict(self, image, **_kw):
                m = np.any(image < 250, axis=2)
                return [
                    SimpleNamespace(
                        depth=SimpleNamespace(data=np.where(m, 2.5, 4.0).astype(np.float32))
                    )
                ]

        return av.PerceptionModels(
            Depth(), Seg(), Pose(), "cpu", {"depth": "fake", "seg": "fake", "pose": "fake"}
        )


@pytest.fixture
def photo_set(tmp_path):
    fake = FakeModels()
    shapes = {"frontal": _front(), "lateral_left": _lateral(), "posterior": _front(mirror=True)}
    paths = {}
    for i, (view, (mask, kps)) in enumerate(shapes.items()):
        image = np.full((H, W, 3), 255, np.uint8)
        image[mask] = (60 + i, 70, 90)  # distinct sums per view
        path = tmp_path / f"{view}.png"
        cv2.imwrite(str(path), image)
        fake.register(cv2.imread(str(path)), kps)
        paths[view] = path
    return tmp_path, paths, fake


def _cfg(paths, tmp_path, **kw):
    return ap.PipelineConfig(
        inputs=dict(paths),
        subject=bc.SubjectInfo("male", 30, 70.0, 174.0, "T1"),
        mesh="none",
        mask_refine="none",
        output_dir=tmp_path,
        save_point_clouds=False,
        **kw,
    )


def test_full_run_without_mesh_writes_the_report(photo_set):
    tmp_path, paths, fake = photo_set
    steps = []
    res = ap.run_pipeline(
        _cfg(paths, tmp_path), lambda i, n, msg: steps.append(i), models=fake.models()
    )
    assert steps[0] == 1 and steps[-1] == len(ap.STEPS)
    out = res.output_dir
    assert out.name.startswith("processed_anthropometry_")
    for name in (
        "anthropometry_result.json",
        "measurements.csv",
        "body_composition.csv",
        "quality_report.csv",
        "run_config.toml",
        "README.txt",
        "summary.png",
        "views/frontal_overlay.jpg",
        "views/lateral_left_depth.png",
        "views/posterior_mask.png",
        "relatorio_pt.html",
        "report_en.html",
    ):
        assert (out / name).is_file(), name
    assert not (out / "body_3d.html").exists()  # no mesh, no mannequin
    r = json.loads((out / "anthropometry_result.json").read_text())
    assert r["schema"] == ap.SCHEMA
    assert r["config"]["mesh_backend"] == "none"
    assert r["quality"]["overall"] in ("pass", "warn")
    # The scale comes from the silhouette: 870 px for 174 cm = 5 px/cm.
    assert r["scale"]["px_per_cm"]["frontal"] == pytest.approx(869 / 174, rel=1e-3)
    by_id = {m["id"]: m for m in r["measurements"]}
    chest = by_id["chest_circ"]
    assert chest["method"] == "silhouette_superellipse"
    # Trunk 120 px x 90 px = 24 x 18 cm: between the ellipse and the rectangle.
    assert geo.ellipse_perimeter(12.0, 9.0) * 0.98 < chest["value"] < 84.0
    assert "silhouette_only_shape_prior" in chest["flags"]
    assert by_id["stature"]["value"] == 174.0
    assert r["body_composition"]["equations_version"] == bc.EQUATIONS_VERSION
    assert r["body_composition"]["ensemble"]["body_fat_pct"] is not None


def test_frontal_failing_the_qc_stops_unless_forced(photo_set, tmp_path):
    _root, paths, fake = photo_set
    mask, kps = _front(top=-30)  # head cut by the top border
    image = np.full((H, W, 3), 255, np.uint8)
    image[mask] = (10, 20, 30)
    bad = tmp_path / "bad_frontal.png"
    cv2.imwrite(str(bad), image)
    fake.register(cv2.imread(str(bad)), kps)
    inputs = dict(paths)
    inputs["frontal"] = bad
    with pytest.raises(ap.AnthropometryError, match="frontal photo failed"):
        ap.run_pipeline(_cfg(inputs, tmp_path), models=fake.models())
    res = ap.run_pipeline(_cfg(inputs, tmp_path, force=True), models=fake.models())
    assert res.result["quality"]["views"]["frontal"]["status"] == "fail"


def test_mesh_required_but_missing_is_an_actionable_error(photo_set, monkeypatch):
    tmp_path, paths, fake = photo_set
    monkeypatch.setattr(ap.amesh, "mesh_backend_available", lambda: (False, "no sam3d"))
    cfg = _cfg(paths, tmp_path)
    cfg.mesh = "sam3d"
    with pytest.raises(ap.AnthropometryError) as exc:
        ap.run_pipeline(cfg, models=fake.models())
    assert "setup_fifa_sam3d" in exc.value.action
    cfg.mesh = "auto"
    res = ap.run_pipeline(cfg, models=fake.models())
    assert any("3D mesh unavailable" in w for w in res.warnings)


def test_validation_against_tape_measures(photo_set):
    tmp_path, paths, fake = photo_set
    ref = tmp_path / "reference.toml"
    ref.write_text(ap.REFERENCE_TEMPLATE)
    res = ap.run_pipeline(_cfg(paths, tmp_path, reference=ref), models=fake.models())
    val = res.result["validation"]
    assert val["n"] >= 3 and val["mae_cm"] is not None
    assert (res.output_dir / "validation.csv").is_file()
    assert val["body_fat"]["reference_pct"] == 15.0


def test_validate_config_messages(tmp_path):
    subj = bc.SubjectInfo("male", 30, 70, 175)
    with pytest.raises(ap.AnthropometryError, match="frontal"):
        ap.validate_config(ap.PipelineConfig(inputs={}, subject=subj))
    f = tmp_path / "frontal.png"
    f.write_bytes(b"x")
    with pytest.raises(ap.AnthropometryError, match="lateral"):
        ap.validate_config(ap.PipelineConfig(inputs={"frontal": f}, subject=subj))
    with pytest.raises(ap.AnthropometryError, match="Subject"):
        ap.validate_config(
            ap.PipelineConfig(inputs={"frontal": f}, subject=bc.SubjectInfo("x", 30, 70, 175))
        )


def test_cli_round_trip_and_reference_subject(tmp_path):
    for name in ("frontal.png", "lado_esq.png", "costas.png"):
        (tmp_path / name).write_bytes(b"x")
    args = ap.build_parser().parse_args(
        [
            "--input-dir",
            str(tmp_path),
            "--height-cm",
            "180",
            "--mass-kg",
            "80",
            "--age",
            "40",
            "--sex",
            "female",
            "--mesh",
            "none",
            "--scale-reference",
            "frontal:10,20,10,120,50",
        ]
    )
    cfg = ap.config_from_args(args)
    assert set(cfg.inputs) == {"frontal", "lateral_left", "posterior"}
    assert cfg.subject == bc.SubjectInfo("female", 40.0, 80.0, 180.0, "")
    cmd = ap.cli_command(cfg)
    again = ap.config_from_args(ap.build_parser().parse_args(cmd[4:]))
    assert again.inputs == cfg.inputs and again.subject == cfg.subject
    assert again.mesh == "none" and again.scale_reference == ("frontal", 10, 20, 10, 120, 50)
    # Subject data can come from the reference file.
    ref = tmp_path / "ref.toml"
    ref.write_text(ap.REFERENCE_TEMPLATE)
    cfg2 = ap.config_from_args(
        ap.build_parser().parse_args(["--input-dir", str(tmp_path), "--reference", str(ref)])
    )
    assert cfg2.subject.height_cm == 178.0 and cfg2.subject.subject_id == "P01"
    with pytest.raises(ap.AnthropometryError, match="Missing subject"):
        ap.config_from_args(ap.build_parser().parse_args(["--input-dir", str(tmp_path)]))


def test_config_template_round_trip(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(ap.config_template())
    flat = ap.config_from_toml(path)
    assert flat["height_cm"] == 178.0 and flat["sex"] == "male"
    assert flat["depth_model"] == av.DEFAULT_DEPTH_MODEL
    assert flat["frontal"] == "frontal.png"


def test_scale_reference_parsing():
    assert ap.parse_scale_reference("posterior:1,2,3,4,5") == ("posterior", 1, 2, 3, 4, 5)
    for bad in ("frontal:1,2,3", "side:1,2,3,4,5", "frontal:1,2,3,4,0", "nonsense"):
        with pytest.raises(Exception):  # noqa: B017 - argparse type errors
            ap.parse_scale_reference(bad)


def test_main_writes_templates_and_dry_runs(tmp_path, capsys):
    tpl = tmp_path / "ref.toml"
    assert ap.main(["--write-reference-template", str(tpl)]) == 0
    assert "[tape_cm]" in tpl.read_text()
    for name in ("frontal.png", "lateral_right.png"):
        (tmp_path / name).write_bytes(b"x")
    rc = ap.main(
        ["--input-dir", str(tmp_path), "--reference", str(tpl), "--mesh", "none", "--dry-run"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Dry run" in out and "lateral_right" in out
    assert (
        ap.main(
            [
                "--input-dir",
                str(tmp_path / "nope"),
                "--height-cm",
                "170",
                "--mass-kg",
                "60",
                "--age",
                "30",
                "--sex",
                "male",
            ]
        )
        == 2
    )


# ---------------------------------------------------------------------------
# Fusion rules
# ---------------------------------------------------------------------------


def _section():
    t = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    hull = np.stack([15 * np.cos(t), 10 * np.sin(t)], 1)
    return geo.MeshSection(geo.polygon_perimeter(hull), 30.0, 20.0, hull, level_t=0.7)


def test_girth_correction_follows_the_silhouette():
    sec = _section()
    same = ap.fuse_girth("waist_circ_who", sec, {}, ap.SilValue(30.0, 0.3), ap.SilValue(20.0, 0.3))
    assert same.value == pytest.approx(sec.value_cm, rel=1e-6)
    assert same.method == "mesh_slice+silhouette_correction"
    wider = ap.fuse_girth("waist_circ_who", sec, {}, ap.SilValue(33.0, 0.3), ap.SilValue(22.0, 0.3))
    assert sec.value_cm < wider.value < 1.1 * sec.value_cm
    assert "method_disagreement" in wider.flags
    clamped = ap.fuse_girth("hip_circ", sec, {}, ap.SilValue(45.0, 0.3), None)
    assert "correction_clamped" in clamped.flags
    assert clamped.sources["correction_wd"][0] == pytest.approx(1.15)


def test_touching_arms_keep_the_mesh_width():
    sec = _section()
    m = ap.fuse_girth("chest_circ", sec, {}, ap.SilValue(25.0, 0.3, ["arms_touching_trunk"]), None)
    assert m.method == "mesh_slice"
    assert m.value == pytest.approx(sec.value_cm)
    assert "silhouette_width_not_used" in m.flags


def test_mesh_uncertainty_uses_the_between_view_spread():
    sec = _section()
    spread = {"waist_circ_who": [70.0, 75.0, 80.0]}
    m = ap.fuse_girth("waist_circ_who", sec, spread, None, None)
    assert m.uncertainty == pytest.approx(5.0)
    tight = ap.fuse_girth("waist_circ_who", sec, {}, None, None)
    assert tight.uncertainty == pytest.approx(ap.MESH_REL_SD_FLOOR * sec.value_cm)


def test_silhouette_girth_without_depth_assumes_a_ratio():
    m = ap.silhouette_girth("thigh_mid_circ_r", ap.SilValue(16.0, 0.4), None, None, "thigh")
    assert m is not None
    assert m.value == pytest.approx(math.pi * 16.0, rel=0.01)  # circle: depth/width prior 1.0
    assert {"depth_assumed", "silhouette_only_shape_prior"} <= set(m.flags)
    assert m.confidence == "low"


def test_cli_command_is_shell_safe(tmp_path):
    p = tmp_path / "with space.png"
    cfg = ap.PipelineConfig(
        inputs={"frontal": p, "lateral_left": p}, subject=bc.SubjectInfo("male", 30, 70, 175)
    )
    line = shlex.join(ap.cli_command(cfg))
    assert "'" in line and "--lateral-left" in line


# ---------------------------------------------------------------------------
# Window (built hidden; skipped without a display)
# ---------------------------------------------------------------------------


def _hidden_root():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    return root


def test_window_and_results_window_build(photo_set, monkeypatch):
    tmp_path, paths, fake = photo_set
    monkeypatch.setattr(ap.amesh, "mesh_backend_available", lambda: (False, "no sam3d"))
    res = ap.run_pipeline(_cfg(paths, tmp_path), models=fake.models())
    root = _hidden_root()
    try:
        ap.build_window(root)
        root.update_idletasks()
        win = ap.results_window(root, res, show=False)
        root.update_idletasks()
        notebook = next(w for w in win.winfo_children() if w.winfo_class() == "TNotebook")
        assert len(notebook.tabs()) == 3
        texts = [
            b.cget("text")
            for frame in win.winfo_children()
            for b in frame.winfo_children()
            if b.winfo_class() == "TButton"
        ]
        assert {"Relatório (PT)", "Report (EN)"} <= set(texts)
        assert "Boneco 3D / 3D body" not in texts
    finally:
        root.destroy()


def test_window_load_reference_fills_the_subject(tmp_path, monkeypatch):
    from tkinter import filedialog

    ref = tmp_path / "ref.toml"
    ref.write_text(
        '[subject]\nid = "P9"\nsex = "female"\nage_years = 22\nmass_kg = 68.5\nheight_cm = 172.0\n'
    )
    monkeypatch.setattr(ap.amesh, "mesh_backend_available", lambda: (False, "no sam3d"))
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **_kw: str(ref))
    root = _hidden_root()

    def walk(w):
        yield w
        for c in w.winfo_children():
            yield from walk(c)

    try:
        ap.build_window(root)
        root.update_idletasks()
        btn = next(
            w
            for w in walk(root)
            if w.winfo_class() == "TButton" and w.cget("text") == "Load reference..."
        )
        btn.invoke()
        fields = [
            w.get()
            for w in btn.master.winfo_children()
            if w.winfo_class() in ("TEntry", "TCombobox")
        ]
        assert fields == ["P9", "female", "22", "68.5", "172"]
        assert str(ref) in [w.get() for w in walk(root) if w.winfo_class() == "TEntry"]
    finally:
        root.destroy()


# ---------------------------------------------------------------------------
# External reference (BIA / DXA report): subject data, composition, volume
# ---------------------------------------------------------------------------

BIA_REF = {
    "subject": {"id": "P9", "sex": "male", "age_years": 22, "mass_kg": 68.0, "height_cm": 172.0},
    "tape_cm": {},
    "composition": {
        "method": "BIA",
        "date": "2026-01-15",
        "body_fat_pct": 18.0,
        "fat_mass_kg": 12.24,
        "fat_free_mass_kg": 55.71,  # 0.05 kg short of the mass: rounding, as on real reports
        "bmi_kg_m2": 22.99,
        "ffmi_kg_m2": 18.83,
    },
}


def _bia_subject(**kw):
    base = {"sex": "male", "age_years": 22.0, "mass_kg": 68.0, "height_cm": 172.0}
    base.update(kw)
    return bc.SubjectInfo(base["sex"], base["age_years"], base["mass_kg"], base["height_cm"], "P9")


def test_reference_composition_is_completed_and_checked():
    ref = ap.reference_composition(BIA_REF, _bia_subject())
    assert ref is not None and ref["method"] == "BIA" and ref["date"] == "2026-01-15"
    # Same mass as the report: its own masses are kept.
    assert ref["fat_mass_kg"] == 12.24 and ref["fat_free_mass_kg"] == 55.71
    assert ref["bmi"] == pytest.approx(68.0 / 1.72**2, abs=1e-3)
    assert {c["id"] for c in ref["checks"]} == {
        "fat_mass_kg",
        "fat_plus_fat_free_kg",
        "bmi",
        "ffmi",
    }
    assert all(c["status"] == "pass" for c in ref["checks"])  # 0.05 kg rounding is fine
    # Only a fat mass: the %fat is derived from it.
    only_fm = {"subject": BIA_REF["subject"], "composition": {"fat_mass_kg": 13.6}}
    d = ap.reference_composition(only_fm, _bia_subject())
    assert (
        d is not None
        and d["body_fat_pct"] == pytest.approx(20.0)
        and d["derived_from"] == "fat_mass_kg"
    )
    # Values that do not add up are flagged.
    broken = {
        "subject": BIA_REF["subject"],
        "composition": {"body_fat_pct": 18.0, "fat_mass_kg": 14.0},
    }
    b = ap.reference_composition(broken, _bia_subject())
    assert b is not None and [c["status"] for c in b["checks"]] == ["warn"]
    # Another day, another mass: the %fat carries over, the masses are recomputed.
    later = ap.reference_composition(BIA_REF, _bia_subject(mass_kg=70.0))
    assert later is not None and later["fat_mass_kg"] == pytest.approx(0.18 * 70.0, abs=1e-3)
    assert ap.reference_composition({"composition": {}}, _bia_subject()) is None


def test_subject_data_are_checked_against_the_reference():
    rows = ap.subject_consistency(_bia_subject(), BIA_REF)
    assert [r["status"] for r in rows] == ["pass"] * 4
    wrong = bc.SubjectInfo("male", 25.0, 75.0, 175.0, "01")
    rows = {r["id"]: r for r in ap.subject_consistency(wrong, BIA_REF)}
    assert rows["sex"]["status"] == "pass"
    assert rows["height_cm"]["status"] == "warn" and rows["height_cm"]["difference"] == 3.0
    assert rows["mass_kg"]["difference"] == pytest.approx(7.0)
    assert rows["age_years"]["status"] == "warn"


def test_implied_girth_inverts_the_equation():
    subject = _bia_subject()
    imp = ap.implied_girth(subject, "rfm_woolcott_bergman_2018", {"waist_circ_iliac": 90.0}, 18.0)
    assert imp is not None and imp["id"] == "waist_circ_iliac" and imp["measured_cm"] == 90.0
    assert imp["implied_cm"] == pytest.approx(20 * 172.0 / (64.0 - 18.0), abs=0.1)
    navy = ap.implied_girth(
        subject,
        "navy_dod_hodgdon_beckett_1984",
        {"waist_circ_iliac": 90.0, "neck_circ": 35.0},
        18.0,
    )
    assert navy is not None
    trial = {"waist_circ_iliac": navy["implied_cm"], "neck_circ": 35.0}
    assert bc.EQUATIONS_BY_ID["navy_dod_hodgdon_beckett_1984"].func(
        subject, trial
    ) == pytest.approx(18.0, abs=0.1)
    assert ap.implied_girth(subject, "deurenberg_1991_bmi", {}, 18.0) is None


def test_expected_body_volume():
    subject = _bia_subject()
    tissue = 68.0 * (0.18 / 0.9007 + 0.82 / 1.100)
    expected = tissue + bc.residual_volume_l(subject) + 0.1
    assert ap.expected_body_volume_l(subject, 18.0) == pytest.approx(expected, rel=1e-6)
    assert 65.0 < expected < 67.0


def test_validation_against_a_bia_report():
    subject = _bia_subject()
    M = ap.Measurement
    meas = [
        M("neck_circ", 35.5, 0.4, "high", "mesh_slice"),
        M("waist_circ_who", 87.4, 1.6, "high", "mesh_slice"),
        M("waist_circ_iliac", 90.6, 1.0, "high", "mesh_slice"),
        M("waist_circ_narrowest", 83.2, 2.3, "medium", "mesh_slice"),
        M("hip_circ", 102.6, 2.8, "low", "mesh_slice"),
        M("body_volume", 70.5, 1.4, "high", "mesh+profile"),
    ]
    inputs = {m.id: bc.MeasureInput(m.value, m.uncertainty, m.confidence) for m in meas}
    composition = bc.estimate_composition(subject, inputs)
    assert composition.body_fat_pct is not None
    val = ap.validate_against(meas, composition, BIA_REF, subject=subject)
    assert val["n"] == 0 and val["body_fat"]["reference_pct"] == 18.0
    rows = {r["id"]: r for r in val["composition_rows"]}
    assert rows["bmi"]["reference"] == 22.99 and rows["bmi"]["error"] == pytest.approx(
        0.0, abs=0.01
    )
    assert rows["body_fat_pct"]["error"] == pytest.approx(composition.body_fat_pct - 18.0, abs=0.01)
    assert rows["ffmi"]["reference"] == 18.83
    eqs = {r["equation"]: r for r in val["equations"]}
    rfm = eqs["rfm_woolcott_bergman_2018"]
    assert rfm["error_pct_points"] > 0 and rfm["implied"]["implied_cm"] < 90.6
    vol = val["volume"]
    assert vol["expected_l"] == pytest.approx(ap.expected_body_volume_l(subject, 18.0), abs=0.01)
    assert vol["excess_pct"] > 5.0 and vol["implied_body_fat_pct"] > 40.0
    warnings = ap.reference_warnings(val)
    assert any("larger than" in w for w in warnings)
    # Wrong subject data entered: flagged.
    wrong = bc.SubjectInfo("male", 25.0, 75.0, 175.0, "01")
    val2 = ap.validate_against(meas, bc.estimate_composition(wrong, inputs), BIA_REF, subject=wrong)
    assert sum("differs from the reference" in w for w in ap.reference_warnings(val2)) == 3


def test_reference_run_writes_the_comparison(photo_set):
    import tomllib

    tmp_path, paths, fake = photo_set
    ref = tmp_path / "reference_bia.toml"
    ref.write_text(
        '[subject]\nsex = "male"\nage_years = 30\nmass_kg = 71.0\nheight_cm = 174.0\n'
        '[composition]\nmethod = "BIA"\nbody_fat_pct = 18.0\nfat_mass_kg = 12.78\n'
    )
    res = ap.run_pipeline(_cfg(paths, tmp_path, reference=ref), models=fake.models())
    val = res.result["validation"]
    assert val["reference_composition"]["body_fat_pct"] == 18.0
    assert {c["id"]: c["status"] for c in val["subject_checks"]}["mass_kg"] == "pass"  # 70 vs 71
    csv_text = (res.output_dir / "reference_comparison.csv").read_text()
    assert "composition,body_fat_pct" in csv_text and "subject,mass_kg" in csv_text
    pt = (res.output_dir / "relatorio_pt.html").read_text(encoding="utf-8")
    assert "Comparação com a referência externa" in pt and "Gordura (referência)" in pt
    with open(res.output_dir / "run_config.toml", "rb") as fh:
        assert tomllib.load(fh)["run"]["anchor_reference"] is True


def test_reference_anchor_flag_round_trip(tmp_path):
    (tmp_path / "frontal.png").write_bytes(b"x")
    args = ap.build_parser().parse_args(
        [
            "--input-dir",
            str(tmp_path),
            "--height-cm",
            "178",
            "--mass-kg",
            "72.5",
            "--age",
            "24",
            "--sex",
            "male",
            "--no-reference-anchor",
        ]
    )
    cfg = ap.config_from_args(args)
    assert cfg.anchor_reference is False
    assert "--no-reference-anchor" in ap.cli_command(cfg)
    assert (
        ap.config_from_args(ap.build_parser().parse_args(ap.cli_command(cfg)[4:])).anchor_reference
        is False
    )


def test_reference_template_includes_wrists_and_bia_extra_fields(tmp_path):
    assert "wrist_circ_r" in ap.REFERENCE_TEMPLATE and "wrist_circ_l" in ap.REFERENCE_TEMPLATE
    ref_path = tmp_path / "ref_bia_extra.toml"
    ref_path.write_text(
        '[subject]\nid = "P1"\nsex = "female"\nage_years = 27\nmass_kg = 61.7\nheight_cm = 160.0\n'
        "[tape_cm]\nwrist_circ_r = 15.0\nwrist_circ_l = 15.0\n"
        '[composition]\nmethod = "BIA"\nbody_fat_pct = 35.6\n'
        "[composition_extra]\nvisceral_fat_level = 4.0\nskeletal_muscle_pct = 28.0\n",
        encoding="utf-8",
    )
    loaded = ap.load_reference(ref_path)
    assert loaded["tape_cm"]["wrist_circ_r"] == 15.0
    assert loaded["composition"]["visceral_fat_level"] == 4.0
    assert loaded["composition"]["skeletal_muscle_pct"] == 28.0
    rc = ap.reference_composition(loaded, bc.SubjectInfo("female", 27.0, 61.7, 160.0, "P1"))
    assert rc is not None
    assert rc["visceral_fat_level"] == 4.0
    assert rc["skeletal_muscle_pct"] == 28.0
    assert rc["skeletal_muscle_mass_kg"] == pytest.approx(0.28 * 61.7, abs=0.01)
    assert any(c["id"] == "skeletal_muscle_lt_ffm" and c["status"] == "pass" for c in rc["checks"])


def test_medial_thigh_contact_and_unobserved_axis_sd():
    # Two thighs touching at x=300 at mid-thigh (s=0.5), separated below (s=0.75)
    m = np.zeros((H, W), bool)
    m[100:520, 240:360] = True
    m[520:700, 245:355] = True  # touching upper/mid thighs (110 px total -> 55 px each)
    m[700:950, 250:290] = True  # separated below
    m[700:950, 310:350] = True
    kp = _kps(
        left_shoulder=(350, 230),
        right_shoulder=(250, 230),
        left_hip=(330, 520),
        right_hip=(270, 520),
        left_knee=(328, 740),
        right_knee=(272, 740),
        left_ankle=(328, 950),
        right_ankle=(272, 950),
    )
    a = av.ViewAnalysis(
        view="frontal",
        path=ap.Path("frontal.png"),
        image_shape=(H, W),
        mask=m,
        keypoints=kp,
        bbox=(240, 100, 360, 950),
        scale=geo.RowScale(5.0, 960.0, 10, 1.0, "test"),
    )
    sm = ap.SilhouetteMeasurer({"frontal": a}, None)
    sil = sm.limb_width("frontal", "left_hip", "left_knee", 0.5, "thigh_l")
    assert sil is not None
    assert "medial_thigh_contact" in sil.flags
    assert sil.value == pytest.approx(55.0 / 5.0, rel=0.05)

    # Single-axis fusion must propagate unobserved orthogonal aspect-ratio uncertainty
    sec = _section()
    m_both = ap.fuse_girth(
        "thigh_mid_circ_l", sec, {}, ap.SilValue(30.0, 0.3), ap.SilValue(20.0, 0.3)
    )
    m_one = ap.fuse_girth("thigh_mid_circ_l", sec, {}, ap.SilValue(30.0, 0.3), None)
    assert m_one.uncertainty > m_both.uncertainty

    # Unrefined mesh without silhouette correction flags unverified_by_silhouette and raises SD
    m_unverified = ap.fuse_girth("thigh_mid_circ_l", sec, {}, None, None, refine_accepted=False)
    assert "unverified_by_silhouette" in m_unverified.flags
    assert m_unverified.confidence != "high"
    assert m_unverified.uncertainty >= ap.MESH_UNREFINED_LIMB_SD_FLOOR * sec.value_cm


def test_lateral_limb_depth_stagger_guard():
    # Lateral mask with aligned legs (ankle x diff = 2 px -> accepted) vs staggered (diff = 60 px -> skipped)
    m = np.zeros((H, W), bool)
    m[500:950, 270:330] = True  # 60 px depth = 12 cm at 5 px/cm
    kp_ok = _kps(
        left_hip=(300, 520),
        left_knee=(300, 740),
        left_ankle=(300, 950),
        right_ankle=(302, 950),
    )
    a_ok = av.ViewAnalysis(
        view="lateral_right",
        path=ap.Path("lateral_right.png"),
        image_shape=(H, W),
        mask=m,
        keypoints=kp_ok,
        bbox=(270, 500, 330, 950),
        scale=geo.RowScale(5.0, 960.0, 10, 1.0, "test"),
    )
    sm_ok = ap.SilhouetteMeasurer({"lateral_right": a_ok}, None)
    d_ok = sm_ok.limb_lateral_depth("left", "knee", "ankle", 0.3, "calf_l")
    assert d_ok is not None and d_ok.value == pytest.approx(12.0, rel=0.05)

    kp_stag = _kps(
        left_hip=(300, 520),
        left_knee=(300, 740),
        left_ankle=(270, 950),
        right_ankle=(330, 950),
    )
    a_stag = av.ViewAnalysis(
        view="lateral_right",
        path=ap.Path("lateral_right.png"),
        image_shape=(H, W),
        mask=m,
        keypoints=kp_stag,
        bbox=(270, 500, 330, 950),
        scale=geo.RowScale(5.0, 960.0, 10, 1.0, "test"),
    )
    sm_stag = ap.SilhouetteMeasurer({"lateral_right": a_stag}, None)
    assert sm_stag.limb_lateral_depth("left", "knee", "ankle", 0.3, "calf_l") is None
