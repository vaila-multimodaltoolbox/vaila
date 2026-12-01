"""Tests of the teaching outputs: tape geometry, reference ranges, renders, 3D viewer, report."""

import base64
import json
import math
import re

import numpy as np
import pytest

from vaila import anthropo_geometry as geo
from vaila import anthropo_mesh as amesh
from vaila import anthropometry_photos as ap
from vaila import anthropometry_report as rep
from vaila import body_composition as bc


def elliptic_cylinder(a, b, y0, y1, n=128):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, z = a * np.cos(t), b * np.sin(t)
    bottom = np.stack([x, np.full(n, y0), z], 1)
    top = np.stack([x, np.full(n, y1), z], 1)
    V = np.vstack([bottom, top, [[0, y0, 0], [0, y1, 0]]])
    cb, ct = 2 * n, 2 * n + 1
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, n + i, j], [j, n + i, n + j], [cb, i, j], [ct, n + j, n + i]]
    return V, np.asarray(F)


def ellipsoid(rx, ry, rz, n_lat=24, n_lon=48):  # noqa: D103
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


def body_keypoints():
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
        "left_knee": (10, 48, 0),
        "right_knee": (-10, 48, 0),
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


# ---------------------------------------------------------------------------
# Tape geometry
# ---------------------------------------------------------------------------


def test_limb_loop_round_trips_to_the_body_frame():
    V, F = elliptic_cylinder(5.0, 5.0, 0.0, 40.0)
    sec = geo.limb_section(V, F, np.array([0.0, 5.0, 0.0]), np.array([0.0, 35.0, 0.0]), 0.5)
    assert sec is not None
    loop = sec.loop_3d()
    assert loop is not None
    assert np.allclose(loop[:, 1], 20.0, atol=1e-6)
    assert np.allclose(np.hypot(loop[:, 0], loop[:, 2]), 5.0, rtol=1e-3)
    assert geo.polygon_perimeter(loop) == pytest.approx(sec.value_cm, rel=1e-9)


def test_trunk_loop_is_the_horizontal_tape_path():
    V, F = elliptic_cylinder(15.0, 10.0, 0.0, 170.0)
    sec = geo.trunk_section(V, F, body_keypoints(), 120.0)
    assert sec is not None
    loop = sec.loop_3d()
    assert loop is not None
    assert np.allclose(loop[:, 1], 120.0)
    assert np.allclose((loop[:, 0] / 15.0) ** 2 + (loop[:, 2] / 10.0) ** 2, 1.0, atol=1e-6)
    assert geo.MeshSection(10.0).loop_3d() is None


def test_measurement_geometry_places_every_measure():
    V, F = elliptic_cylinder(15.0, 10.0, 0.0, 170.0)
    K = body_keypoints()
    chest = geo.trunk_section(V, F, K, 120.0)
    assert chest is not None
    sections = {
        "chest_circ": chest,
        "upper_arm_length_l": geo.MeshSection(27.0),
        "biacromial_breadth": geo.MeshSection(36.0),
        "trunk_length": geo.MeshSection(57.0),
        "chest_breadth": geo.MeshSection(30.0),
        "chest_depth": geo.MeshSection(20.0),
        "stature": geo.MeshSection(170.0),
        "crotch_height": geo.MeshSection(80.0),
        "bideltoid_breadth": geo.MeshSection(30.0),
    }
    g = geo.measurement_geometry(sections, K, standing_vertices_cm=V, standing_kps_cm=K)
    json.dumps(g)  # JSON-ready
    assert set(g["loops"]) == {"chest_circ"}
    seg = g["segments"]
    assert seg["upper_arm_length_l"]["points"] == [[15, 140, 0], [30, 115, 0]]
    assert "upper_arm_length_r" not in seg  # only measures that exist
    a, b = np.asarray(seg["chest_breadth"]["points"])
    assert np.linalg.norm(b - a) == pytest.approx(30.0, abs=0.1)
    a, b = np.asarray(seg["chest_depth"]["points"])
    assert np.linalg.norm(b - a) == pytest.approx(20.0, abs=0.1)
    st = np.asarray(seg["stature"]["points"])
    assert seg["stature"]["frame"] == "standing"
    assert st[:, 1].tolist() == [0.0, 170.0]
    assert np.asarray(seg["crotch_height"]["points"])[1, 1] == pytest.approx(80.0)
    assert set(g["keypoints"]) == {"neutral", "standing"}


# ---------------------------------------------------------------------------
# Reference ranges and text
# ---------------------------------------------------------------------------


def test_reference_ranges():
    bmi = rep.bmi_scale()
    assert [bmi.band_of(v).key for v in (17.0, 24.49, 25.0, 41.0)] == [
        "low",
        "good",
        "warn",
        "high",
    ]
    young = rep.body_fat_scale("male", 25)
    assert [b.lo for b in young.bands[1:]] == [8.0, 20.0, 25.0]
    assert young.band_of(23.8).en == "Overweight"
    assert rep.body_fat_scale("male", 45).bands[1].lo == 11.0
    assert rep.body_fat_scale("female", 30).bands[1].lo == 21.0
    assert "outside" in rep.body_fat_scale("female", 85).note_en
    assert rep.waist_scale("female").band_of(85.0).key == "warn"
    assert rep.waist_scale("male").band_of(85.0).key == "good"
    assert rep.whtr_scale().band_of(0.51).key == "warn"
    assert rep.whr_scale("male").band_of(0.90).key == "high"


def test_classification_sentences():
    txt = rep.classify_sentence(rep.body_fat_scale("male", 25), 23.8, "pt", (15.0, 32.7))
    assert "Sobrepeso" in txt and "Saudável" in txt and "Obesidade" in txt and "15,0" in txt
    assert "near the band limit" in rep.classify_sentence(rep.bmi_scale(), 24.8, "en")
    assert rep.classify_sentence(rep.bmi_scale(), None, "en") == "not computed"


def test_number_format():
    assert rep.num(1234.56, 1, "pt") == "1234,6"
    assert rep.num(1234.56, 1, "en") == "1234.6"
    assert rep.num(None) == "—" and rep.num(float("nan")) == "—" and rep.num("x") == "—"


def test_every_measurement_and_check_is_explained():
    for d in geo.MEASUREMENT_DEFS:
        assert rep.measure_help(d.id, "pt") and rep.measure_help(d.id, "en"), d.id
    for check in (
        "single_person",
        "full_body_visible",
        "person_scale",
        "sharpness",
        "keypoint_confidence",
        "knee_extension",
        "feet_planted",
        "arms_separation",
        "view_yaw",
        "depth_stature_consistency",
        "mesh_fit_iou",
    ):
        assert set(rep.CHECK_TEXT[check]) == {"name", "tip"}
    assert rep.method_text("mesh_slice+silhouette_correction", "pt") == (
        "fatia da malha 3D + corrigida pelas fotos"
    )
    assert rep.flag_text("unknown_flag", "en") == "unknown flag"


def test_range_svg_marks_the_value_and_interval():
    svg = rep.range_svg(rep.body_fat_scale("male", 25), 23.8, "pt", (15.0, 32.7))
    assert "23,8 %" in svg and 'class="ci"' in svg and "Saudável" in svg
    assert 'class="marker"' not in rep.range_svg(rep.bmi_scale(), None, "en")


# ---------------------------------------------------------------------------
# Renders and viewer geometry
# ---------------------------------------------------------------------------


def test_render_body_draws_the_body_and_the_tape():
    V, F = ellipsoid(20.0, 85.0, 12.0)
    V = V + np.array([0.0, 85.0, 0.0])
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = np.stack([20.2 * np.cos(t), np.full_like(t, 85.0), 12.2 * np.sin(t)], 1)
    style = rep.RingStyle(ring, "#0aac23", 3)
    for yaw in (0.0, 180.0):
        img = rep.render_body(V, F, yaw=yaw, pitch=8.0, size=(200, 400), rings=[style])
        assert img.shape == (400, 200, 3)
        assert (img < 245).any(axis=2).mean() > 0.1  # the body
        green = (np.abs(img.astype(int) - np.array([35, 172, 10])).sum(axis=2) < 60).sum()
        assert green > 30, yaw  # the tape, seen from the front and from the back


def test_ribbon_and_tube_triangles():
    t = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    loop = np.stack([10 * np.cos(t), np.full_like(t, 50.0), 10 * np.sin(t)], 1)
    rib = rep.ribbon_triangles(loop, width=1.0)
    assert rib.shape == (36 * 6, 3)
    assert np.abs(rib[:, 1] - 50.0).max() == pytest.approx(0.5)
    tube = rep.tube_triangles([0, 0, 0], [0, 30, 0])
    assert len(tube) % 3 == 0 and np.isfinite(tube).all() and np.ptp(tube[:, 1]) >= 30.0
    assert rep.tube_triangles([1, 1, 1], [1, 1, 1]).shape == (0, 3)


# ---------------------------------------------------------------------------
# Whole report from a synthetic run folder
# ---------------------------------------------------------------------------


def fake_run(tmp_path, *, with_mesh=True):
    out = tmp_path / "processed_anthropometry_20260101_000000"
    (out / "mesh").mkdir(parents=True)
    (out / "views").mkdir()
    subject = bc.SubjectInfo("male", 25, 75.0, 175.0, "T1")
    M = ap.Measurement
    meas = [
        M("stature", 175.0, 0.0, "high", "input_anchor"),
        M("neck_circ", 37.0, 0.5, "high", "mesh_slice"),
        M(
            "waist_circ_who",
            89.4,
            1.6,
            "high",
            "mesh_slice+silhouette_correction",
            {"mesh_cm": 87.9, "silhouette_corrected_cm": 90.5},
            ["arm_loop_excluded"],
        ),
        M("waist_circ_iliac", 92.7, 1.0, "high", "mesh_slice"),
        M("waist_circ_narrowest", 85.2, 2.3, "medium", "mesh_slice"),
        M("hip_circ", 105.0, 2.8, "low", "mesh_slice", {}, ["correction_clamped"]),
        M("trunk_length", 57.0, 0.9, "high", "mesh", {}, ["joint_centre_model"]),
        M("body_volume", 71.6, 1.4, "high", "mesh"),
    ]
    inputs = {m.id: bc.MeasureInput(m.value, m.uncertainty, m.confidence) for m in meas}
    inputs["body_volume_l"] = inputs.pop("body_volume")
    comp = bc.estimate_composition(subject, inputs).to_dict()
    result = {
        "schema": ap.SCHEMA,
        "vaila_version": "0.4.19",
        "created": "2026-11-27T10:00:00-03:00",
        "subject": subject.to_dict(),
        "config": {"focal_px": 2200.0, "focal_source": "default_diagonal_guess"},
        "quality": {
            "overall": "warn",
            "views": {
                "frontal": {
                    "status": "warn",
                    "yaw_deg": 2.0,
                    "mesh_fit": {"iou": 0.86},
                    "checks": [
                        {
                            "id": "arms_separation",
                            "status": "warn",
                            "value": 1.0,
                            "message_pt": "Braços encostados.",
                            "message_en": "Arms touching.",
                        },
                        {"id": "sharpness", "status": "pass", "value": 300.0},
                    ],
                }
            },
        },
        "scale": {
            "stature_estimates_cm": {
                "input": 175.0,
                "mesh_native": 174.2,
                "silhouette_hair_shoes": 186.3,
                "depth_metric": 132.8,
                "reference_object": None,
            },
            "scale_error_pct": {
                "mesh_native": -0.5,
                "silhouette_hair_shoes": 6.5,
                "depth_metric": -24.1,
            },
            "mesh_scale_factor": 1.0045,
        },
        "measurements": [m.to_dict() for m in meas],
        "indices": comp["indices"],
        "body_composition": {
            "equations_version": comp["equations_version"],
            "estimates": comp["estimates"],
            "ensemble": comp["ensemble"],
            "equations": bc.equations_table(),
        },
        "validation": None,
        "warnings": [],
    }
    (out / "anthropometry_result.json").write_text(json.dumps(result), encoding="utf-8")
    import cv2

    cv2.imwrite(str(out / "views" / "frontal_overlay.jpg"), np.full((60, 40, 3), 128, np.uint8))
    if with_mesh:
        V, F = ellipsoid(20.0, 85.0, 12.0)
        V = V + np.array([0.0, 85.0, 0.0])
        amesh.write_obj(out / "mesh" / "fused_neutral.obj", V, F)
        amesh.write_obj(out / "mesh" / "fused_standing.obj", V, F)
        r = 20.0 * math.sqrt(1 - (15.0 / 85.0) ** 2)
        t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        ring = np.stack([r * np.cos(t), np.full_like(t, 100.0), 0.6 * r * np.sin(t)], 1)
        geometry = {
            "loops": {"waist_circ_who": ring.round(2).tolist()},
            "segments": {
                "trunk_length": {"frame": "neutral", "points": [[0, 150, 0], [0, 90, 0]]},
                "stature": {"frame": "standing", "points": [[0, 0, 14], [0, 170, 14]]},
            },
        }
        (out / "mesh" / "measurement_geometry.json").write_text(json.dumps(geometry))
    return out


def _viewer_payload(html_text):
    m = re.search(r'<script type="application/json" id="vb-data">(.*?)</script>', html_text, re.S)
    assert m is not None
    return json.loads(m.group(1))


def test_build_reports_end_to_end(tmp_path):
    out = fake_run(tmp_path)
    written = rep.build_reports(out)
    assert set(written) == {"report_pt", "report_en", "body_3d_html", "body_views_png", "loops_obj"}
    for path in written.values():
        assert path.is_file() and path.stat().st_size > 0
    pt = written["report_pt"].read_text(encoding="utf-8")
    en = written["report_en"].read_text(encoding="utf-8")
    for sid in ("summary", "ranges", "body", "measures", "composition", "quality", "scale", "refs"):
        assert f'id="{sid}"' in pt and f'id="{sid}"' in en
    assert "Perímetro da cintura" in pt and "Waist girth" in en
    assert "89,4 ± 1,6" in pt and "89.4 ± 1.6" in en
    assert 'data-mid="waist_circ_who"' in pt
    assert "palpite padrão pela diagonal" in pt  # translated focal source
    assert "<script src" not in pt and "<link" not in pt  # self-contained, works offline
    assert ">None<" not in pt and ">nan<" not in pt
    # Viewer payload: mesh decodes to the right sizes, items numbered in table order.
    payload = _viewer_payload(pt)
    V, F = amesh.read_obj(out / "mesh" / "fused_neutral.obj")
    assert len(base64.b64decode(payload["faces"])) == F.size * 2  # uint16
    assert len(base64.b64decode(payload["poses"]["neutral"])) == V.size * 2  # int16
    items = {it["id"]: it for it in payload["items"]}
    assert items["waist_circ_who"]["num"] == 1 and items["waist_circ_who"]["kind"] == "ring"
    assert items["stature"]["frame"] == "standing" and items["trunk_length"]["num"] == 3
    overlay = np.frombuffer(base64.b64decode(payload["overlay"]), np.float32).reshape(-1, 3)
    assert sum(it["count"] for it in payload["items"]) == len(overlay)
    loops_obj = written["loops_obj"].read_text()
    assert "o waist_circ_who" in loops_obj and "o stature_standing" in loops_obj


def test_report_without_mesh_explains_why(tmp_path):
    out = fake_run(tmp_path, with_mesh=False)
    written = rep.build_reports(out)
    assert set(written) == {"report_pt", "report_en"}
    pt = written["report_pt"].read_text(encoding="utf-8")
    assert "setup_fifa_sam3d.sh" in pt and "vb-data" not in pt


def test_cli_rebuilds_the_report(tmp_path, capsys):
    out = fake_run(tmp_path)
    assert ap.main(["--rebuild-report", str(out)]) == 0
    assert "relatorio_pt.html" in capsys.readouterr().out
    assert ap.main(["--rebuild-report", str(tmp_path / "nope")]) == 2


# ---------------------------------------------------------------------------
# The subject's own mannequin: texture, DEXA regions, personalisation
# ---------------------------------------------------------------------------


def fake_subject_run(tmp_path):
    """fake_run + a textured subject mesh, body parts, A/G levels and the regional model."""
    import cv2

    from vaila import body_regions as br

    out = fake_run(tmp_path)
    V, F = ellipsoid(20.0, 85.0, 12.0, n_lat=40, n_lon=64)
    V = V + np.array([0.0, 85.0, 0.0])
    theta = np.arctan2(V[:, 2], V[:, 0])
    T = np.stack([(theta + np.pi) / (2 * np.pi), V[:, 1] / 170.0], 1)
    tex = np.zeros((64, 64, 3), np.uint8)
    tex[:32] = (30, 40, 200)  # BGR: red-ish top half of the image (v high = upper body)
    tex[32:] = (200, 60, 30)
    cv2.imwrite(str(out / "mesh" / "subject_texture.jpg"), tex)
    for name in ("neutral", "standing"):
        amesh.write_textured_obj(
            out / "mesh" / f"subject_{name}.obj", V, F, T, F, "subject_texture.jpg"
        )
    K = body_keypoints()
    labels = np.full(len(V), br.PART_INDEX["trunk"])
    labels[V[:, 1] > br.chin_y(K)] = br.PART_INDEX["head"]
    labels = br.assign_parts(V, labels, K, br.crotch_y_of(K))
    vols = br.region_volumes(V, F, labels, K, step=1.0)
    geometry = json.loads((out / "mesh" / "measurement_geometry.json").read_text())
    geometry["vertex_parts"] = [int(v) for v in labels]
    geometry["parts"] = list(br.PARTS)
    geometry["region_levels"] = vols["levels"]
    (out / "mesh" / "measurement_geometry.json").write_text(json.dumps(geometry))
    result = json.loads((out / "anthropometry_result.json").read_text())
    ens = result["body_composition"]["ensemble"]
    result["regional_composition"] = br.regional_composition(
        vols,
        sex="male",
        age=25,
        height_cm=175,
        mass_kg=75,
        body_fat_pct=ens["body_fat_pct"],
        body_fat_sd=ens["sd_pct"],
        fat_mass_kg=ens["fat_mass_kg"],
    )
    result["config"]["refine_shape"] = True
    result["mesh"] = {
        "refinement": {
            "accepted": False,
            "mean_iou_before": 0.847,
            "mean_iou_after": 0.850,
            "volume_change_pct": 40.3,
            "reason": "body volume at equal stature +40 %",
            "views": {"frontal": {"iou_before": 0.86, "iou_after": 0.86}},
        },
        "texture": {"size_px": 64, "photo_coverage": 0.856},
        "profile": {"targets": {"waist_circ_who": {"mesh_cm": 87.9, "target_cm": 89.4}}},
    }
    (out / "anthropometry_result.json").write_text(json.dumps(result), encoding="utf-8")
    return out


def test_subject_mannequin_report_and_viewer(tmp_path):
    out = fake_subject_run(tmp_path)
    run = rep.load_run(out)
    assert run.subject and run.texture is not None and run.texcoords is not None
    assert run.faces is not None and run.neutral is not None
    photo = rep.face_colors_photo(run)
    assert photo is not None and photo.shape == (len(run.faces), 3)
    upper = run.neutral[run.faces[:, 0], 1] > 150
    assert (photo[upper, 0] > 150).all()  # red top half of the texture lands on the upper body
    dexa = rep.dexa_vertex_colors(run)
    assert dexa is not None and dexa.shape == (len(run.neutral), 3)
    written = rep.build_reports(out)
    pt = written["report_pt"].read_text(encoding="utf-8")
    en = written["report_en"].read_text(encoding="utf-8")
    assert 'id="regions"' in pt and "Isto não é um DEXA" in pt and "This is not a DEXA scan" in en
    assert 'data-region="trunk"' in pt and "Androide (A)" in pt and "Gynoid (G)" in en
    assert "Como o boneco foi personalizado" in pt
    assert "o volume do corpo mudaria 40 %" in pt  # rejection reason in Portuguese
    assert "87,9 → 89,4 cm" in pt
    payload = _viewer_payload(pt)
    assert payload["mode"] == "photo" and payload["texture"].startswith("data:image/jpeg;base64,")
    assert payload["uv"] and payload["region"] and payload["dexa_rgb"] and payload["has_regions"]
    vmap = np.frombuffer(base64.b64decode(payload["vmap"]), np.uint16)
    assert len(vmap) >= len(run.neutral) and vmap.max() == len(run.neutral) - 1
    assert len(base64.b64decode(payload["uv"])) == len(vmap) * 4
    assert {"trunk", "leg_l", "leg_r", "android", "gynoid"} <= set(payload["regions"])
    kinds = {it["id"]: it["kind"] for it in payload["items"]}
    assert kinds.get("box_android") == "box" and kinds.get("box_gynoid") == "box"
    viewer = written["body_3d_html"].read_text(encoding="utf-8")
    assert 'data-region="leg_l"' in viewer


def test_build_subject_body_stretches_to_the_report():
    from vaila import anthropo_geometry as geo2
    from vaila import body_regions as br

    V, F = ellipsoid(13.0, 85.0, 10.0, n_lat=120, n_lon=96)
    V = V + np.array([0.0, 85.0, 0.0])
    K = body_keypoints()
    y = geo2.level_y(geo2.trunk_frame(K), 0.70)
    sec = geo2.trunk_section(V, F, K, y)
    assert sec is not None
    target = 1.04 * sec.value_cm
    body = amesh.BodyMesh(F, V, K, V.copy(), K.copy(), 1.0, 170.0, "frontal")
    meas = [
        ap.Measurement(
            "waist_circ_who", target, 1.0, "high", "mesh_slice", {"correction_wd": [1.0, 1.0]}
        )
    ]
    sb = ap.build_subject_body(body, {"waist_circ_who": sec}, meas, None)
    sec2 = geo2.trunk_section(sb.neutral, F, K, y)
    assert sec2 is not None and sec2.value_cm == pytest.approx(target, rel=2e-3)
    assert np.allclose(sb.standing - V, sb.neutral - V)  # same stretch on the photo pose
    assert set(np.unique(sb.labels)) >= {br.PART_INDEX["trunk"], br.PART_INDEX["head"]}
    assert br.PART_INDEX["leg_l"] in sb.labels and br.PART_INDEX["leg_r"] in sb.labels


def test_report_with_an_external_reference(tmp_path):
    """A BIA report as reference: comparison block, anchored regions, flagged subject data."""
    out = fake_subject_run(tmp_path)
    result = json.loads((out / "anthropometry_result.json").read_text())
    subject = bc.SubjectInfo("male", 25, 75.0, 175.0, "T1")
    meas = [
        ap.Measurement(d["id"], d["value"], d["uncertainty"], d["confidence"], d["method"])
        for d in result["measurements"]
    ]
    inputs = {m.id: bc.MeasureInput(m.value, m.uncertainty, m.confidence) for m in meas}
    inputs["body_volume_l"] = inputs.pop("body_volume")
    reference = {
        "subject": {"sex": "male", "age_years": 25, "mass_kg": 75.0, "height_cm": 170.0},
        "tape_cm": {},
        "composition": {"method": "BIA", "date": "2026-01-15", "body_fat_pct": 18.5},
    }
    val = ap.validate_against(
        meas, bc.estimate_composition(subject, inputs), reference, subject=subject
    )
    result["validation"] = val
    result["regional_composition"]["anchor"] = {
        "source": "reference",
        "method": "BIA",
        "date": "2026-01-15",
        "body_fat_pct": 18.5,
        "photo_estimate_pct": result["body_composition"]["ensemble"]["body_fat_pct"],
    }
    (out / "anthropometry_result.json").write_text(json.dumps(result), encoding="utf-8")
    written = rep.build_reports(out)
    pt = written["report_pt"].read_text(encoding="utf-8")
    en = written["report_en"].read_text(encoding="utf-8")
    assert "Comparação com a referência externa" in pt and "Comparison with the external" in en
    assert "Gordura (referência)" in pt and "BIA 2026-01-15" in pt
    assert "estatura 175 ≠ 170" in pt and "height 175 ≠ 170" in en  # wrong height entered
    assert "Âncora:" in pt and "Anchor:" in en
    assert 'class="refline"' in pt  # reference line on the forest plot
    assert "O que daria a referência" in pt
    assert "Uma pessoa não calibra o método" in pt
    assert "sem medidas de fita" not in pt and "não traz medidas de fita" in pt
