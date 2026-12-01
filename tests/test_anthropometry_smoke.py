"""Opt-in smoke test of the photo anthropometry pipeline with the REAL weights.

Skipped unless ``VAILA_ANTHRO_SMOKE_DIR`` points at a folder with frontal /
lateral / posterior photos. Subject data come from ``reference.toml`` (or the
first ``reference*.toml``) in that folder when present (see
``--write-reference-template``), else placeholders.

    VAILA_ANTHRO_SMOKE_DIR=~/data/Preto/antrop uv run --no-sync pytest \\
        tests/test_anthropometry_smoke.py -v
"""

import json
import os
from pathlib import Path

import pytest

from vaila import anthropo_mesh as amesh
from vaila import anthropo_views as av
from vaila import anthropometry_photos as ap
from vaila import body_composition as bc

SMOKE_DIR = os.environ.get("VAILA_ANTHRO_SMOKE_DIR", "")
MODELS = av.default_models_dir()

pytestmark = pytest.mark.skipif(
    not SMOKE_DIR
    or not Path(SMOKE_DIR).expanduser().is_dir()
    or not (MODELS / av.DEFAULT_DEPTH_MODEL).is_file(),
    reason="set VAILA_ANTHRO_SMOKE_DIR to a photo folder (and have the YOLO26 weights)",
)


def _config(tmp_path, mesh):
    folder = Path(SMOKE_DIR).expanduser()
    ref = folder / "reference.toml"
    if not ref.is_file():
        ref = next(iter(sorted(folder.glob("reference*.toml"))), ref)
    subject = bc.SubjectInfo("male", 24, 70.0, 175.0, "smoke")
    if ref.is_file():
        s = ap.load_reference(ref)["subject"]
        subject = bc.SubjectInfo(
            s.get("sex", "male"),
            float(s.get("age_years", 24)),
            float(s.get("mass_kg", 70)),
            float(s.get("height_cm", 175)),
            str(s.get("id", "smoke")),
        )
    return ap.PipelineConfig(
        inputs=av.discover_views(folder),
        subject=subject,
        mesh=mesh,
        output_dir=tmp_path,
        reference=ref if ref.is_file() else None,
        save_point_clouds=False,
    )


@pytest.mark.parametrize("mesh", ["none", "sam3d"])
def test_real_photos(tmp_path, mesh):
    if mesh == "sam3d" and not amesh.mesh_backend_available()[0]:
        pytest.skip("SAM 3D Body not installed")
    cfg = _config(tmp_path, mesh)
    res = ap.run_pipeline(cfg)
    r = res.result
    assert (res.output_dir / "anthropometry_result.json").is_file()
    assert r["config"]["mesh_backend"] == ("sam3d_mhr" if mesh == "sam3d" else "none")
    ids = {m["id"] for m in r["measurements"]}
    assert {"waist_circ_who", "hip_circ", "neck_circ"} <= ids
    if mesh == "sam3d":
        native = r["scale"]["stature_estimates_cm"]["mesh_native"]
        assert abs(native - cfg.subject.height_cm) / cfg.subject.height_cm < 0.10
    # Teaching outputs: both reports always, the 3D mannequin only with the mesh.
    assert (res.output_dir / "relatorio_pt.html").is_file()
    assert (res.output_dir / "report_en.html").is_file()
    assert (res.output_dir / "body_3d.html").is_file() == (mesh == "sam3d")
    if mesh == "sam3d":
        geometry = json.loads((res.output_dir / "mesh" / "measurement_geometry.json").read_text())
        assert {"waist_circ_who", "hip_circ", "neck_circ"} <= set(geometry["loops"])
        # The subject's mannequin: textured, with body parts and the DEXA-style regions.
        assert (res.output_dir / "mesh" / "subject_neutral.obj").is_file()
        assert (res.output_dir / "mesh" / "subject_texture.jpg").is_file()
        assert len(geometry["vertex_parts"]) == 18439
        rc = r["regional_composition"]
        assert rc["rows"]["total"]["mass_kg"] == pytest.approx(cfg.subject.mass_kg, abs=0.05)
        assert 0.85 < rc["volume_to_mass_factor"] < 1.15  # mesh volume consistent with the mass
        val = r.get("validation") or {}
        if val.get("reference_composition"):
            # A measured %fat (BIA/DXA) anchors the regions and is compared with the photos.
            ref_bf = val["reference_composition"]["body_fat_pct"]
            assert rc["anchor"]["source"] == "reference"
            assert rc["indices"]["total_fat_pct"] == pytest.approx(ref_bf, abs=0.01)
            assert rc["rows"]["total"]["fat_pct"] == pytest.approx(ref_bf, abs=0.15)
            assert (res.output_dir / "reference_comparison.csv").is_file()
            assert {row["id"] for row in val["composition_rows"]} >= {"bmi", "body_fat_pct"}
        volume = next(m for m in r["measurements"] if m["id"] == "body_volume")
        assert volume["value"] == pytest.approx(rc["rows"]["total"]["volume_l"], rel=0.02)
        refine = r["mesh"]["refinement"]
        if refine["accepted"]:
            assert abs(refine["volume_change_pct"]) <= 5.0
    # Photos whose feet touch the bottom border are reported, not hidden.
    for view, d in r["quality"]["views"].items():
        borders = next(c for c in d["checks"] if c["id"] == "full_body_visible")
        assert borders["status"] in ("pass", "warn", "fail"), view
