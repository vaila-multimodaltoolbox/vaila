"""
Tests for vaila/cmj_video.py (CMJ from video with a vertical-reference calibration).

Update Date: 02 December 2026
Version: 0.4.19

Synthetic data only: fake athlete sheets (made-up values), tiny videos written with OpenCV,
a monkeypatched pose backend that returns a synthetic pixel jump. No GPU, no real data.
The real-data smoke test is skipped when the folder is not available.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vaila import cmj_video as cv  # noqa: E402
from vaila.cmj_calibration import CropInfo, VerticalCalibration  # noqa: E402

cv2 = pytest.importorskip("cv2")

SECRET = "SEGREDO-NAO-COPIAR"


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _write_video(path: Path, width: int, height: int, n_frames: int, fps: float = 30.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((height, width, 3), (i * 7) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def _calibration(
    width=1920, height=1080, *, mpp=0.0029, floor=1000.0, spot=960.0, fps=None, crop=None
):
    top = floor - 2.0 / mpp
    calib = VerticalCalibration.from_points(
        "calib.mp4", 0, width, height, [(spot, floor), (spot, top)], [0.0, 2.0], fps=fps
    )
    calib.crop = crop
    return calib


def _write_sheet_csv(folder: Path, rows: list[dict], *, delimiter=",") -> Path:
    cols = list(rows[0])
    lines = [delimiter.join(cols)]
    lines += [delimiter.join(str(r[c]) for c in cols) for r in rows]
    path = folder / "fichas_atletas.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "videos"
    d.mkdir()
    return d


# ----------------------------------------------------------------------------
# athlete sheets
# ----------------------------------------------------------------------------
class TestAthletesTable:
    def test_csv_with_comma_decimals_and_semicolon_delimiter(self, folder):
        _write_sheet_csv(
            folder,
            [
                {
                    "sample_id": "anaSalto",
                    "video_mp4": "anaSalto.mp4",
                    "video_fps": "119,88012",
                    "massa_corporal_kg": "34,05",
                    "estatura_total_cm": "141,5",
                    "nome_completo": SECRET,
                },
                {
                    "sample_id": "beaSalto",
                    "video_mp4": "beaSalto.mp4",
                    "video_fps": "",
                    "massa_corporal_kg": "",
                    "estatura_total_cm": "",
                    "nome_completo": SECRET,
                },
            ],
            delimiter=";",
        )
        table = cv.load_athletes_table(folder)
        ana = table["anaSalto"]
        assert ana.mass_kg == pytest.approx(34.05)
        assert ana.stature_cm == pytest.approx(141.5)
        assert ana.fps == pytest.approx(119.88012)
        assert table["beaSalto"].mass_kg is None and table["beaSalto"].fps is None

    def test_csv_key_from_sample_id_when_no_video_column(self, folder):
        _write_sheet_csv(folder, [{"sample_id": "caioSalto", "mass_kg": "30.5"}])
        assert cv.load_athletes_table(folder)["caioSalto"].mass_kg == pytest.approx(30.5)

    def test_nested_json_and_fps_fraction_without_calibration_fps(self, folder):
        data = {
            "dataset": "x",
            "video_calibracao": {"arquivo": "calib.mp4", "fps": 25.0},
            "atletas": [
                {
                    "sample_id": "duduSalto",
                    "arquivos": {"video_mp4": "duduSalto.mp4", "video_calibracao_mp4": "calib.mp4"},
                    "identificacao": {
                        "nome_completo": SECRET,
                        "responsavel_legal": {"email": SECRET, "whatsapp": SECRET},
                    },
                    "antropometria_maturacao": {
                        "massa_corporal_kg": 28.25,
                        "estatura_total_cm": None,
                    },
                    "video": {"fps": 60.0, "fps_fracao": "60/1"},
                }
            ],
        }
        (folder / "fichas_atletas.json").write_text(json.dumps(data), encoding="utf-8")
        table = cv.load_athletes_table(folder)
        assert set(table) == {"duduSalto"}
        info = table["duduSalto"]
        assert info.mass_kg == pytest.approx(28.25)
        assert info.fps == pytest.approx(60.0)  # not the 25 fps of the calibration video
        assert info.stature_cm is None

    def test_sidecar_json_fills_what_the_sheet_lacks(self, folder):
        _write_sheet_csv(
            folder,
            [{"sample_id": "eduSalto", "video_mp4": "eduSalto.mp4", "massa_corporal_kg": "31"}],
        )
        (folder / "eduSalto.json").write_text(
            json.dumps(
                {
                    "arquivos": {"video_mp4": "eduSalto.mp4"},
                    "antropometria_maturacao": {"massa_corporal_kg": 99, "estatura_total_cm": 150},
                    "video": {"fps": 59.94},
                }
            ),
            encoding="utf-8",
        )
        info = cv.load_athletes_table(folder)["eduSalto"]
        assert info.mass_kg == pytest.approx(31.0)  # the CSV wins over the sidecar
        assert info.stature_cm == pytest.approx(150.0)
        assert info.fps == pytest.approx(59.94)

    def test_sidecar_without_video_key_uses_the_file_stem(self, folder):
        (folder / "fabioSalto.json").write_text(json.dumps({"mass_kg": 40}), encoding="utf-8")
        assert cv.load_athletes_table(folder)["fabioSalto"].mass_kg == 40.0

    def test_only_the_whitelisted_fields_are_kept(self, folder):
        _write_sheet_csv(
            folder,
            [
                {
                    "sample_id": "gigaSalto",
                    "video_mp4": "gigaSalto.mp4",
                    "massa_corporal_kg": "30",
                    "nome_completo": SECRET,
                    "documento_numero": SECRET,
                    "responsavel_email": SECRET,
                }
            ],
        )
        (folder / "gigaSalto.json").write_text(
            json.dumps({"identificacao": {"nome_completo": SECRET}, "video": {"fps": 120}}),
            encoding="utf-8",
        )
        table = cv.load_athletes_table(folder)
        assert set(cv.AthleteInfo.__dataclass_fields__) == {
            "key",
            "mass_kg",
            "stature_cm",
            "fps",
            "full_w_px",
            "full_h_px",
        }
        assert SECRET not in repr(table)

    def test_corrupt_json_is_ignored(self, folder):
        (folder / "x.json").write_text("{not json", encoding="utf-8")
        (folder / "fichas_atletas.json").write_text("[1, 2", encoding="utf-8")
        assert cv.load_athletes_table(folder) == {}

    def test_calibration_names_from_the_sheets(self, folder):
        _write_sheet_csv(
            folder,
            [{"sample_id": "a", "video_mp4": "a.mp4", "video_calibracao_mp4": "rod_calib_x.mp4"}],
        )
        (folder / "fichas_atletas.json").write_text(
            json.dumps({"video_calibracao": {"arquivo": "other_ref.mp4"}, "atletas": []}),
            encoding="utf-8",
        )
        assert cv.find_calibration_names(folder) == {"rod_calib_x.mp4", "other_ref.mp4"}


class TestToFloat:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("34,05", 34.05),
            (" 7 ", 7.0),
            ("919001/7666", 919001 / 7666),
            (30, 30.0),
            ("1,234.5", 1234.5),
        ],
    )
    def test_valid(self, text, expected):
        assert cv._to_float(text) == pytest.approx(expected)

    @pytest.mark.parametrize("text", ["", None, "abc", "1/0", float("nan"), True])
    def test_invalid(self, text):
        assert cv._to_float(text) is None


# ----------------------------------------------------------------------------
# trials
# ----------------------------------------------------------------------------
class TestDiscoverTrials:
    def _setup(self, folder):
        for name in (
            "ana.mp4",
            "bea.mov",
            "calib_rod.mp4",
            "ana_roi.mp4",
            "named_in_sheet.mp4",
            ".hidden.mp4",
        ):
            _write_video(folder / name, 16, 12, 2)
        (folder / "notes.txt").write_text("x")
        (folder / "processed_cmj_video_20261201_000000").mkdir()
        _write_video(folder / "processed_cmj_video_20261201_000000" / "inside.mp4", 16, 12, 2)
        (folder / "sub").mkdir()
        _write_video(folder / "sub" / "deep.mp4", 16, 12, 2)
        _write_sheet_csv(
            folder,
            [
                {
                    "sample_id": "ana",
                    "video_mp4": "ana.mp4",
                    "video_calibracao_mp4": "named_in_sheet.mp4",
                    "massa_corporal_kg": "30,5",
                    "video_fps": "119,88",
                }
            ],
            delimiter=";",
        )

    def test_exclusions(self, folder):
        self._setup(folder)
        calib = _calibration()
        trials = cv.discover_trials(folder, calib)
        assert [t.video.name for t in trials] == ["ana.mp4", "bea.mov"]

    def test_calibration_video_of_the_toml_is_excluded(self, folder):
        _write_video(folder / "ana.mp4", 16, 12, 2)
        _write_video(folder / "reference_pole.mp4", 16, 12, 2)
        calib = _calibration()
        calib.calibration_video = "reference_pole.mp4"
        assert [t.stem for t in cv.discover_trials(folder, calib)] == ["ana"]

    def test_fps_priority_sheet_then_calibration_then_container(self, folder):
        self._setup(folder)
        trials = {t.stem: t for t in cv.discover_trials(folder, _calibration(fps=100.0))}
        assert trials["ana"].fps == pytest.approx(119.88) and trials["ana"].fps_source == "sheet"
        assert (
            trials["bea"].fps == pytest.approx(100.0) and trials["bea"].fps_source == "calibration"
        )
        trials = {t.stem: t for t in cv.discover_trials(folder, _calibration(fps=None))}
        assert trials["bea"].fps_source == "container"
        assert trials["bea"].fps == pytest.approx(30.0, abs=0.5)

    def test_mass_sheet_default_or_missing(self, folder):
        self._setup(folder)
        calib = _calibration()
        trials = {t.stem: t for t in cv.discover_trials(folder, calib)}
        assert (
            trials["ana"].mass_kg == pytest.approx(30.5)
            and trials["ana"].mass_source == "sheet:exact"
        )
        assert trials["bea"].mass_kg is None
        trials = {t.stem: t for t in cv.discover_trials(folder, calib, default_mass_kg=33.0)}
        assert trials["bea"].mass_kg == 33.0 and trials["bea"].mass_source == "default"
        assert trials["ana"].mass_kg == pytest.approx(30.5)


# ----------------------------------------------------------------------------
# ROI video
# ----------------------------------------------------------------------------
class TestPrepareRoi:
    def test_identity_when_size_equals_the_calibration_video(self, tmp_path):
        video = _write_video(tmp_path / "v.mp4", 64, 48, 4)
        calib = _calibration(64, 48, floor=40.0, spot=32.0, mpp=0.01)
        path, method = cv.prepare_roi_video(video, calib, tmp_path / "work")
        assert method == "identity" and path == video
        assert not (tmp_path / "work").exists()

    def test_error_without_crop_geometry(self, tmp_path):
        video = _write_video(tmp_path / "v.mp4", 64, 48, 4)
        calib = _calibration(32, 24, floor=20.0, spot=16.0, mpp=0.01)
        with pytest.raises(ValueError, match="no crop geometry"):
            cv.prepare_roi_video(video, calib, tmp_path / "work")

    def test_error_when_the_video_is_not_the_full_frame_of_the_crop(self, tmp_path):
        video = _write_video(tmp_path / "v.mp4", 64, 48, 4)
        crop = CropInfo(x=4, y=2, w=32, h=24, out_w=32, out_h=24, full_w=128, full_h=96)
        calib = _calibration(32, 24, floor=20.0, spot=16.0, mpp=0.01, crop=crop)
        with pytest.raises(ValueError, match="not the full frame"):
            cv.prepare_roi_video(video, calib, tmp_path / "work")

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    def test_crop_with_ffmpeg_keeps_size_and_frame_count_and_is_cached(self, tmp_path):
        video = _write_video(tmp_path / "v.mp4", 128, 96, 9)
        crop = CropInfo(x=20, y=10, w=64, h=48, out_w=96, out_h=72, full_w=128, full_h=96)
        calib = _calibration(96, 72, floor=60.0, spot=48.0, mpp=0.01, crop=crop)
        try:
            roi, method = cv.prepare_roi_video(video, calib, tmp_path / "work")
        except RuntimeError as exc:  # no libx264 in this ffmpeg build
            pytest.skip(str(exc))
        assert method == "crop" and roi.name == "v_roi.mp4"
        w, h, _fps, n = cv.video_geometry(roi)
        assert (w, h, n) == (96, 72, 9)
        mtime = roi.stat().st_mtime_ns
        roi2, method2 = cv.prepare_roi_video(video, calib, tmp_path / "work")
        assert method2 == "crop-cached" and roi2 == roi and roi2.stat().st_mtime_ns == mtime

    @staticmethod
    def _pattern_video(path: Path, width=128, height=96, n_frames=6) -> Path:
        rng = np.random.default_rng(3)
        base = cv2.GaussianBlur(rng.integers(0, 255, (height, width), dtype=np.uint8), (0, 0), 1.6)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
        for i in range(n_frames):
            frame = cv2.cvtColor(np.roll(base, i, axis=1) if i % 2 else base, cv2.COLOR_GRAY2BGR)
            writer.write(frame)
        writer.release()
        return path

    @staticmethod
    def _peak(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
        """Circular cross-correlation peak (dy, dx) of two gray images, zero-mean."""
        a = a.astype(np.float64) - a.mean()
        b = b.astype(np.float64) - b.mean()
        corr = np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real
        dy, dx = np.unravel_index(int(np.argmax(corr)), corr.shape)
        h, w = corr.shape
        return int(dy if dy <= h // 2 else dy - h), int(dx if dx <= w // 2 else dx - w)

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    def test_roi_has_zero_shift_against_resize_video(self, tmp_path):
        from vaila import resize_video

        video = self._pattern_video(tmp_path / "src.mp4")
        # odd crop origin and size, scaled to an even size: the case that shifted the ffmpeg crop
        crop = CropInfo(x=21, y=11, w=61, h=45, out_w=62, out_h=46, full_w=128, full_h=96)
        calib = _calibration(62, 46, floor=40.0, spot=30.0, mpp=0.01, crop=crop)
        try:
            roi, method = cv.prepare_roi_video(video, calib, tmp_path / "work")
        except RuntimeError as exc:
            pytest.skip(str(exc))
        assert method == "crop"
        ref = tmp_path / "ref.avi"
        resize_video.resize_with_opencv(str(video), str(ref), 1, roi=(21, 11, 61, 45))
        assert cv.video_geometry(ref)[:2] == (62, 46)

        def gray(path, index):
            frame = cv.read_video_frame(path, index)
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for index in (0, 3):
            a, b = gray(roi, index), gray(ref, index)
            assert a.shape == b.shape == (46, 62)
            assert self._peak(a, b) == (0, 0)
            assert self._peak(a, np.roll(b, (1, 2), axis=(0, 1))) != (0, 0)  # test is sensitive

    def test_crop_rect_follows_resize_video_clamping(self):
        crop = CropInfo(x=687.9, y=3.2, w=637.7, h=1072.0, out_w=638, out_h=1072)
        assert cv.crop_rect(crop, 1920, 1080) == (687, 3, 637, 1072)
        edge = CropInfo(x=1900, y=0, w=100, h=50, out_w=100, out_h=50)
        assert cv.crop_rect(edge, 1920, 1080) == (1900, 0, 20, 50)

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    def test_roi_made_by_another_method_is_not_reused(self, tmp_path):
        video = self._pattern_video(tmp_path / "v.mp4")
        crop = CropInfo(x=20, y=10, w=64, h=48, out_w=96, out_h=72, full_w=128, full_h=96)
        calib = _calibration(96, 72, floor=60.0, spot=48.0, mpp=0.01, crop=crop)
        work = tmp_path / "work"
        work.mkdir()
        # an ROI left by the old ffmpeg crop: right size and frame count, but no method marker
        shutil.copy2(_write_video(tmp_path / "old.mp4", 96, 72, 6), work / "v_roi.mp4")
        try:
            _roi, method = cv.prepare_roi_video(video, calib, work)
        except RuntimeError as exc:
            pytest.skip(str(exc))
        assert method == "crop"  # regenerated, not "crop-cached"
        marker = json.loads((work / "v_roi.json").read_text(encoding="utf-8"))
        assert marker["method"] == cv.ROI_METHOD == "opencv-crop-linear-v2"
        assert cv.prepare_roi_video(video, calib, work)[1] == "crop-cached"
        marker["method"] = "ffmpeg-crop-v1"
        (work / "v_roi.json").write_text(json.dumps(marker), encoding="utf-8")
        assert cv.prepare_roi_video(video, calib, work)[1] == "crop"


# ----------------------------------------------------------------------------
# pose cache
# ----------------------------------------------------------------------------
class TestAthleteMatching:
    def _table(self, *keys):
        return {k: cv.AthleteInfo(k, mass_kg=30.0 + i) for i, k in enumerate(keys)}

    def test_strip_vaila_suffixes(self):
        assert cv.strip_vaila_suffixes("henriquezSalto_crop_687_3_637_1072_1x") == "henriquezSalto"
        assert cv.strip_vaila_suffixes("anaSalto_crop_1_2_3_4_2.5x_roi") == "anaSalto"
        assert cv.strip_vaila_suffixes("anaSalto_roi") == "anaSalto"
        assert cv.strip_vaila_suffixes("anaSalto") == "anaSalto"

    def test_match_order_exact_stripped_prefix(self):
        table = self._table("anaSalto", "beaSalto", "caioSalto")
        info, how, warn = cv.match_athlete("anaSalto", table)
        assert info is table["anaSalto"] and how == "exact" and warn is None
        info, how, _ = cv.match_athlete("beaSalto_crop_687_3_637_1072_1x", table)
        assert info is table["beaSalto"] and how == "stripped"
        info, how, _ = cv.match_athlete("caioSalto_take2_crop_1_2_3_4_1x", table)
        assert info is table["caioSalto"] and how == "prefix"
        assert cv.match_athlete("zeSalto_crop_1_2_3_4_1x", table) == (None, "none", None)
        info, how, _ = cv.match_athlete("anaSalto_roi", table)
        assert how == "stripped"

    def test_exact_beats_prefix(self):
        table = self._table("ana", "anaSalto")
        assert cv.match_athlete("anaSalto", table)[1:] == ("exact", None)

    def test_ambiguous_prefix_gives_no_match_and_a_warning(self):
        table = self._table("ana", "anaSa")
        info, how, warn = cv.match_athlete("anaSalto2_crop_1_2_3_4_1x", table)
        assert info is None and how == "none"
        assert warn is not None and "ambiguous" in warn and "ana" in warn

    def test_discover_trials_uses_the_sheet_key_as_the_athlete(self, folder, capsys):
        _write_sheet_csv(
            folder,
            [
                {
                    "sample_id": "henriquezSalto",
                    "video_mp4": "henriquezSalto.mp4",
                    "massa_corporal_kg": "34.05",
                    "video_fps": "119.88",
                    "video_largura_px": "1920",
                    "video_altura_px": "1080",
                    "nome_completo": SECRET,
                },
                {
                    "sample_id": "anaSalto",
                    "video_mp4": "anaSalto.mp4",
                    "massa_corporal_kg": "30",
                    "video_fps": "",
                    "video_largura_px": "",
                    "video_altura_px": "",
                    "nome_completo": "",
                },
                {
                    "sample_id": "anaSaltoB",
                    "video_mp4": "anaSaltoB.mp4",
                    "massa_corporal_kg": "31",
                    "video_fps": "",
                    "video_largura_px": "",
                    "video_altura_px": "",
                    "nome_completo": "",
                },
            ],
        )
        for name in (
            "henriquezSalto_crop_687_3_637_1072_1x.mp4",
            "anaSaltoBZ_crop_687_3_637_1072_1x.mp4",
            "calib_cmj_bastao_crop_687_3_637_1072_1x.mp4",
        ):
            _write_video(folder / name, 16, 12, 2)
        trials = {t.stem: t for t in cv.discover_trials(folder, _calibration())}
        assert set(trials) == {
            "henriquezSalto_crop_687_3_637_1072_1x",
            "anaSaltoBZ_crop_687_3_637_1072_1x",
        }
        hen = trials["henriquezSalto_crop_687_3_637_1072_1x"]
        assert hen.athlete_key == "henriquezSalto" and hen.athlete == "henriquezSalto"
        assert hen.mass_kg == pytest.approx(34.05) and hen.mass_source == "sheet:stripped"
        assert hen.fps == pytest.approx(119.88) and hen.fps_source == "sheet"
        assert (hen.full_w_px, hen.full_h_px) == (1920.0, 1080.0)
        amb = trials["anaSaltoBZ_crop_687_3_637_1072_1x"]
        assert amb.athlete_key is None and amb.mass_kg is None and amb.mass_source == "none"
        assert amb.athlete == amb.stem
        assert "ambiguous" in capsys.readouterr().out
        assert SECRET not in repr(trials)

    def test_default_mass_still_applies_when_unmatched(self, folder):
        _write_video(folder / "zeSalto_crop_1_2_3_4_1x.mp4", 16, 12, 2)
        t = cv.discover_trials(folder, _calibration(), default_mass_kg=33.0)[0]
        assert t.mass_kg == 33.0 and t.mass_source == "default" and t.athlete_key is None

    def test_reports_use_the_sheet_key(self, trial_setup_like=None):
        trial = cv.Trial(
            video=Path("kidSalto_crop_1_2_3_4_1x.mp4"),
            stem="kidSalto_crop_1_2_3_4_1x",
            mass_kg=30.0,
            fps=120.0,
            athlete_key="kidSalto",
        )
        assert trial.athlete == "kidSalto"


class TestFullSizeAndPrincipal:
    CROP = CropInfo(x=687.0, y=3.0, w=637.0, h=1072.0, out_w=638, out_h=1072)

    def _trial(self, tmp_path, **kw):
        return cv.Trial(
            video=tmp_path / "kid_crop.mp4", stem="kid_crop", mass_kg=30.0, fps=120.0, **kw
        )

    def test_parse_full_size(self):
        assert cv.parse_full_size("1920x1080") == (1920, 1080)
        assert cv.parse_full_size("1920 X 1080") == (1920, 1080)
        assert cv.parse_full_size((1280, 720)) == (1280, 720)
        for bad in ("1920", "axb", "0x5", "1x2x3"):
            with pytest.raises(ValueError, match="1920x1080"):
                cv.parse_full_size(bad)
        assert cv.make_focal_spec(1314.0, full_size="1920x1080") == cv.FocalSpec(
            focal_px=1314.0, full_size=(1920, 1080)
        )

    def test_principal_formula_and_source_priority(self, tmp_path):
        calib = _calibration(638, 1072, crop=self.CROP)
        trial = self._trial(tmp_path, full_w_px=1920.0, full_h_px=1080.0)
        roi = trial.video  # the video IS the ROI (already cropped)
        pp, src = cv.resolve_principal(trial, roi, calib, None)
        assert pp == (
            pytest.approx((960 - 687) * 638 / 637),
            pytest.approx((540 - 3) * 1072 / 1072),
        )
        assert src.startswith("sheet video size") and "1920x1080" in src
        # the calibration crop beats the sheet
        crop = CropInfo(**{**self.CROP.__dict__, "full_w": 2000, "full_h": 1000})
        pp, src = cv.resolve_principal(trial, roi, _calibration(638, 1072, crop=crop), None)
        assert pp is not None
        assert src.startswith("calibration crop") and pp[0] == pytest.approx(
            (1000 - 687) * 638 / 637
        )
        # --full-size beats both
        spec = cv.FocalSpec(focal_px=1.0, full_size=(3840, 2160))
        pp, src = cv.resolve_principal(trial, roi, _calibration(638, 1072, crop=crop), spec)
        assert pp is not None
        assert src.startswith("--full-size") and pp[1] == pytest.approx(2160 / 2 - 3)

    def test_principal_unknown_when_no_size_is_known(self, tmp_path):
        calib = _calibration(638, 1072, crop=self.CROP)
        trial = self._trial(tmp_path)
        pp, src = cv.resolve_principal(trial, trial.video, calib, None)
        assert pp is None and "ROI centre" in src and "--full-size" in src

    def test_no_principal_when_the_full_video_is_used_or_there_is_no_crop(self, tmp_path):
        trial = self._trial(tmp_path)
        calib = _calibration(638, 1072, crop=self.CROP)
        pp, src = cv.resolve_principal(trial, tmp_path / "work" / "kid_roi.mp4", calib, None)
        assert pp is None and "full video" in src
        pp, src = cv.resolve_principal(trial, trial.video, _calibration(), None)
        assert pp is None and "full frame" in src

    def test_acquire_pose_passes_principal_and_no_full_video_for_a_precropped_video(
        self, tmp_path, monkeypatch
    ):
        trial = self._trial(tmp_path, full_w_px=1920.0, full_h_px=1080.0)
        px = pd.DataFrame({"frame_index": [0], "nose_x": 1.0})
        calls = []

        def fake_get_pose(roi, backend, workdir, **kw):
            calls.append((backend, kw))
            return cv.PoseOutput(df=px, source=backend, runtime_s=1.0, units="m" if kw else "px")

        monkeypatch.setattr(cv, "get_pose", fake_get_pose)
        cv.acquire_pose(
            trial,
            trial.video,
            _calibration(638, 1072, crop=self.CROP),
            "yolo3d_mono",
            tmp_path,
            spot_xy=None,
            focal=cv.FocalSpec(focal_px=1314.0),
        )
        kw = calls[-1][1]
        assert kw["full_video"] is None
        x, y, source = kw["principal"]
        assert x == pytest.approx((960 - 687) * 638 / 637) and y == pytest.approx(537.0)
        assert source.startswith("sheet video size")
        # a video cropped here is mapped from the full video instead
        cv.acquire_pose(
            trial,
            tmp_path / "work" / "kid_roi.mp4",
            _calibration(638, 1072, crop=self.CROP),
            "yolo3d_mono",
            tmp_path,
            spot_xy=None,
            focal=cv.FocalSpec(focal_px=1314.0),
        )
        kw = calls[-1][1]
        assert kw["full_video"] == trial.video and kw["principal"][0] is None

    def test_run_pose_forwards_principal_only_when_cmj_ai_accepts_it(self, tmp_path, monkeypatch):
        seen = {}

        class R:
            df = pd.DataFrame({"frame_index": [0]})
            source, runtime_s, person_id, sam_dir, notes, units = (
                "yolo3d_mono",
                1.0,
                None,
                None,
                [],
                "m",
            )

        class AiNew:
            def yolo3d_mono_pose(self, roi, workdir, *, calib, principal_px=None, **kw):
                seen["pp"] = principal_px
                return R()

        class AiOld:
            def yolo3d_mono_pose(self, roi, workdir, *, calib, **kw):
                return R()

        calib = _calibration()

        def run():
            return cv.run_pose(
                tmp_path / "r.mp4",
                "yolo3d_mono",
                tmp_path,
                calib=calib,
                focal_px=1314.0,
                principal_px=(273.4, 537.0),
            )

        monkeypatch.setattr(cv, "_cmj_ai", lambda: AiNew())
        run()
        assert seen["pp"] == (273.4, 537.0)
        monkeypatch.setattr(cv, "_cmj_ai", lambda: AiOld())
        out = run()
        assert any("principal point not passed" in n for n in out.notes)

    def test_cache_key_and_row_carry_the_principal(self, tmp_path, monkeypatch):
        video = _write_video(tmp_path / "roi.mp4", 32, 24, 4)
        calls = []

        def fake(roi_video, backend, workdir, *, spot_xy=None, mp_config=None, calib=None, **kw):
            calls.append(kw.get("principal_px"))
            return cv.PoseOutput(
                df=pd.DataFrame({"frame_index": range(4), "nose_y": 1.0}),
                source=backend,
                runtime_s=1.0,
                units="m",
            )

        monkeypatch.setattr(cv, "run_pose", fake)
        f = (1314.0, "--focal-px")
        a = cv.get_pose(
            video, "yolo3d_mono", tmp_path / "w", focal=f, principal=(273.4, 537.0, "sheet")
        )
        assert a.meta["principal_px"] == [273.4, 537.0] and a.meta["principal_source"] == "sheet"
        assert cv.get_pose(
            video, "yolo3d_mono", tmp_path / "w", focal=f, principal=(273.4, 537.0, "sheet")
        ).cached
        assert not cv.get_pose(
            video, "yolo3d_mono", tmp_path / "w", focal=f, principal=(300.0, 500.0, "--full-size")
        ).cached
        assert calls == [(273.4, 537.0), (300.0, 500.0)]
        assert cv._principal(a, 0) == 273.4 and np.isnan(
            cv._principal(cv.PoseOutput(df=a.df, source="x", runtime_s=0.0), 0)
        )

    def test_cli_full_size_option(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(cv, "run_batch", lambda folder, **kw: seen.update(kw) or Path("r.html"))
        cv.main(
            [
                "run",
                "-i",
                "d",
                "--backend",
                "yolo3d_mono",
                "--focal-px",
                "1314",
                "--full-size",
                "1920x1080",
            ]
        )
        assert seen["focal"] == cv.FocalSpec(focal_px=1314.0, full_size=(1920, 1080))
        assert cv.main(["run", "-i", "d", "--focal-px", "1314", "--full-size", "big"]) == 1
        cmd = cv.build_cli_command(Path("d"), mode="run", focal_px=1314.0, full_size="1920x1080")
        assert cv._build_parser().parse_args(cmd[3:]).full_size == "1920x1080"


class TestPoseCache:
    def test_cache_reuse_and_no_cache(self, tmp_path, monkeypatch):
        video = _write_video(tmp_path / "roi.mp4", 32, 24, 6)
        calls = []

        def fake(roi_video, backend, workdir, *, spot_xy=None, mp_config=None, calib=None, **kw):
            calls.append(backend)
            df = pd.DataFrame(
                {"frame_index": range(6), "nose_x": 1.0, "nose_y": 2.0, "nose_z": 0.0}
            )
            return cv.PoseOutput(df=df, source=backend, runtime_s=1.5, notes=["fake"])

        monkeypatch.setattr(cv, "run_pose", fake)
        work = tmp_path / "work"
        first = cv.get_pose(video, "mediapipe", work)
        second = cv.get_pose(video, "mediapipe", work)
        assert calls == ["mediapipe"] and not first.cached and second.cached
        assert second.runtime_s == pytest.approx(1.5)
        assert (work / "pose_mediapipe.csv").is_file()
        cv.get_pose(video, "mediapipe", work, use_cache=False)
        assert calls == ["mediapipe", "mediapipe"]
        cv.get_pose(video, "sapiens2", work)
        assert calls[-1] == "sapiens2"

    def test_cache_with_wrong_frame_count_is_recomputed(self, tmp_path, monkeypatch):
        video = _write_video(tmp_path / "roi.mp4", 32, 24, 6)
        work = tmp_path / "work"
        work.mkdir()
        pd.DataFrame({"frame_index": range(3), "nose_x": 0.0}).to_csv(
            work / "pose_mediapipe.csv", index=False
        )
        calls = []

        def fake(roi_video, backend, workdir, *, spot_xy=None, mp_config=None, calib=None, **kw):
            calls.append(1)
            return cv.PoseOutput(
                df=pd.DataFrame({"frame_index": range(6), "nose_x": 0.0}),
                source="mediapipe",
                runtime_s=0.1,
            )

        monkeypatch.setattr(cv, "run_pose", fake)
        out = cv.get_pose(video, "mediapipe", work)
        assert calls and len(out.df) == 6

    def test_cache_is_keyed_by_the_mediapipe_configuration(self, tmp_path, monkeypatch):
        video = _write_video(tmp_path / "roi.mp4", 32, 24, 6)
        override = tmp_path / "markerless.toml"
        override.write_text("[mediapipe]\nmodel_complexity = 1\n", encoding="utf-8")
        seen = []

        def fake(roi_video, backend, workdir, *, spot_xy=None, mp_config=None, calib=None, **kw):
            seen.append(mp_config)
            df = pd.DataFrame({"frame_index": range(6), "nose_x": 1.0, "nose_y": 2.0})
            return cv.PoseOutput(df=df, source=backend, runtime_s=1.0)

        monkeypatch.setattr(cv, "run_pose", fake)
        work = tmp_path / "work"
        assert cv.get_pose(video, "mediapipe", work).cached is False
        assert cv.get_pose(video, "mediapipe", work).cached is True
        # another configuration: not reused, recomputed, and then cached under its own key
        assert cv.get_pose(video, "mediapipe", work, mp_config=override).cached is False
        assert cv.get_pose(video, "mediapipe", work, mp_config=override).cached is True
        assert cv.get_pose(video, "mediapipe", work).cached is False
        assert seen == [None, override, None]
        meta = json.loads((work / "pose_mediapipe.json").read_text(encoding="utf-8"))
        assert meta["config_key"] == cv.MEDIAPIPE_CONFIG_KEY
        # a cache written without a key (older run) is not trusted
        meta.pop("config_key")
        (work / "pose_mediapipe.json").write_text(json.dumps(meta), encoding="utf-8")
        assert cv.get_pose(video, "mediapipe", work).cached is False

    def test_config_key_changes_with_the_override_content(self, tmp_path):
        a = tmp_path / "a.toml"
        b = tmp_path / "b.toml"
        a.write_text("x = 1\n", encoding="utf-8")
        b.write_text("x = 2\n", encoding="utf-8")
        assert cv.mediapipe_config_key(None) == cv.MEDIAPIPE_CONFIG_KEY
        keys = {cv.mediapipe_config_key(a), cv.mediapipe_config_key(b), cv.MEDIAPIPE_CONFIG_KEY}
        assert len(keys) == 3 and cv.mediapipe_config_key(a).startswith("mediapipe-batch-")

    def test_recomputing_the_pose_drops_the_stale_depth_cache(self, tmp_path, monkeypatch):
        video = _write_video(tmp_path / "roi.mp4", 32, 24, 6)
        work = tmp_path / "work"
        work.mkdir()
        (work / "depth_mediapipe.json").write_text("{}", encoding="utf-8")
        monkeypatch.setattr(
            cv,
            "run_pose",
            lambda *a, **k: cv.PoseOutput(
                df=pd.DataFrame({"frame_index": range(6), "nose_y": 1.0}), source="x", runtime_s=0.0
            ),
        )
        cv.get_pose(video, "mediapipe", work)
        assert not (work / "depth_mediapipe.json").exists()

    def test_unknown_backend(self, tmp_path):
        with pytest.raises(ValueError, match="unknown backend"):
            cv.run_pose(tmp_path / "x.mp4", "nope", tmp_path)

    def test_ai_backend_without_the_module_gives_a_clear_error(self, tmp_path, monkeypatch):
        def boom():
            raise RuntimeError("the AI backends need vaila/cmj_ai.py")

        monkeypatch.setattr(cv, "_cmj_ai", boom)
        with pytest.raises(RuntimeError, match="cmj_ai"):
            cv.run_pose(tmp_path / "x.mp4", "sapiens2", tmp_path)


class _Lm:
    def __init__(self, x, y):
        self.x, self.y = x, y


def _fake_pose(foot_x, foot_y):
    """33 landmarks, all at (foot_x, foot_y) in normalised coordinates (100 x 200 image)."""
    return [_Lm(foot_x, foot_y) for _ in range(33)]


class TestPoseImport:
    def _df(self, n):
        return pd.DataFrame(
            {"frame_index": range(n), "nose_y": 1.0, "left_heel_y": 2.0, "left_foot_index_y": 3.0}
        )

    def test_key_matching_is_explicit(self):
        assert cv.pose_cache_keys("henriquezSalto") == ["henriquezSalto", "henriquez"]
        assert cv.pose_cache_keys("ana") == ["ana"]
        assert cv.pose_cache_keys("Salto") == ["Salto"]
        assert cv.pose_cache_keys("a_Salto_2") == ["a_Salto_2", "a_"]

    def test_exact_stem_wins_over_the_prefix(self, tmp_path):
        for key in ("lorenzoSalto", "lorenzo"):
            (tmp_path / key).mkdir()
            (tmp_path / key / "x.csv").write_text(key, encoding="utf-8")
        found = cv.find_in_pose_cache(tmp_path, "lorenzoSalto", "x.csv")
        assert found is not None and found.parent.name == "lorenzoSalto"
        (tmp_path / "lorenzoSalto" / "x.csv").unlink()
        found = cv.find_in_pose_cache(tmp_path, "lorenzoSalto", "x.csv")
        assert found is not None and found.parent.name == "lorenzo"
        assert cv.find_in_pose_cache(tmp_path, "mesquitaSalto", "x.csv") is None
        assert cv.find_in_pose_cache(None, "x", "x.csv") is None

    def test_import_validates_rows_and_columns(self, tmp_path):
        d = tmp_path / "lucca"
        d.mkdir()
        self._df(10).to_csv(d / "sapiens2_mp33.csv", index=False)
        (d / "record.json").write_text(
            json.dumps({"sap_runtime_s": 715.5, "nome": SECRET}), encoding="utf-8"
        )
        out = cv.import_pose(tmp_path, "sapiens2", "luccaSalto", 10)
        assert out is not None and out.provenance == "imported" and out.runtime_s == 715.5
        assert SECRET not in json.dumps(out.notes)
        with pytest.raises(ValueError, match="refusing"):
            cv.import_pose(tmp_path, "sapiens2", "luccaSalto", 11)
        assert cv.import_pose(tmp_path, "sam3d", "luccaSalto", 10) is None
        pd.DataFrame({"a": [1]}).to_csv(d / "sam3d_mp33.csv", index=False)
        with pytest.raises(ValueError, match="columns"):
            cv.import_pose(tmp_path, "sam3d", "luccaSalto", 1)

    def test_get_pose_prefers_cache_then_import_then_compute(self, tmp_path, monkeypatch):
        video = _write_video(tmp_path / "mesquitaSalto_roi.mp4", 32, 24, 6)
        imp = tmp_path / "imp" / "mesquita"
        imp.mkdir(parents=True)
        self._df(6).to_csv(imp / "yolo26depth_mp33.csv", index=False)
        monkeypatch.setattr(
            cv, "run_pose", lambda *a, **k: pytest.fail("must not recompute an imported pose")
        )
        work = tmp_path / "work"
        first = cv.get_pose(video, "yolo26depth", work, import_dir=tmp_path / "imp")
        assert first.provenance == "imported" and not first.cached
        again = cv.get_pose(video, "yolo26depth", work, import_dir=tmp_path / "imp")
        assert again.cached and again.provenance == "imported"  # provenance survives the cache
        # no table for this backend: computed
        monkeypatch.setattr(
            cv,
            "run_pose",
            lambda *a, **k: cv.PoseOutput(df=self._df(6), source="sam3d", runtime_s=1.0),
        )
        out = cv.get_pose(video, "sam3d", work, import_dir=tmp_path / "imp")
        assert out.provenance == "computed"
        # wrong row count in the import folder is an error, not a silent recompute
        self._df(7).to_csv(imp / "sam3d_mp33.csv", index=False)
        with pytest.raises(ValueError, match="refusing"):
            cv.get_pose(video, "sam3d", tmp_path / "work2", import_dir=tmp_path / "imp")

    def test_sam_folder_hint_comes_from_record_json(self, tmp_path):
        sam = tmp_path / "somewhere" / "sam3"
        sam.mkdir(parents=True)
        d = tmp_path / "imp" / "ana"
        d.mkdir(parents=True)
        (d / "record.json").write_text(json.dumps({"sam_dir": str(sam)}), encoding="utf-8")
        work = tmp_path / "work"
        work.mkdir()
        cv._import_hint_sam_dir(tmp_path / "imp", "anaSalto", work)
        assert cv._find_sam_dir(work) == sam
        (d / "record.json").write_text(json.dumps({"sam_dir": "/does/not/exist"}), encoding="utf-8")
        work2 = tmp_path / "work2"
        work2.mkdir()
        cv._import_hint_sam_dir(tmp_path / "imp", "anaSalto", work2)
        assert cv._find_sam_dir(work2) is None

    def test_silhouette_import_and_events(self, tmp_path):
        n = 300
        bottom = np.full(n, 984.0)
        bottom[150:200] = 984.0 - 60.0 * np.sin(np.linspace(0, np.pi, 50))  # a jump
        table = pd.DataFrame(
            {"frame_index": range(n), "bottom_row_px": bottom, "top_row_px": 300.0}
        )
        d = tmp_path / "imp" / "duduSalto"
        d.mkdir(parents=True)
        table.to_csv(d / "silhouette.csv", index=False)
        video = _write_video(tmp_path / "duduSalto_roi.mp4", 32, 24, n)
        work = tmp_path / "work"
        got, prov = cv.load_silhouette_table(
            work, import_dir=tmp_path / "imp", stem="duduSalto", n_frames=n
        )
        assert prov == "imported" and got is not None and len(got) == n
        ev = cv.get_silhouette_events(
            video, work, 120.0, import_dir=tmp_path / "imp", stem="duduSalto"
        )
        assert ev["provenance"] == "imported" and "imported" in ev["source"]
        assert 148 <= ev["takeoff_frame"] <= 156 and 194 <= ev["landing_frame"] <= 202
        with pytest.raises(ValueError, match="refusing"):
            cv.load_silhouette_table(
                tmp_path / "w2", import_dir=tmp_path / "imp", stem="duduSalto", n_frames=n + 1
            )
        none, prov = cv.load_silhouette_table(tmp_path / "w3", import_dir=None, stem="x")
        assert none is None and prov == "none"


class TestBackendWiring:
    def test_cost_order_and_defaults(self):
        assert cv.BACKENDS == ("mediapipe", "yolo26depth", "sam3d", "sapiens2", "yolo3d_mono")
        assert cv.BACKENDS[:4] == cv.POLE_BACKENDS and "yolo3d_mono" not in cv.POLE_BACKENDS

    def test_yolo26depth_is_dispatched_to_cmj_ai(self, tmp_path, monkeypatch):
        calls = {}

        class FakeAi:
            def yolo26depth_pose(self, roi, workdir, *, spot_xy=None):
                calls["args"] = (roi, workdir, spot_xy)
                return cv.PoseOutput(
                    df=pd.DataFrame({"frame_index": [0]}), source="yolo26depth", runtime_s=3.0
                )

        monkeypatch.setattr(cv, "_cmj_ai", lambda: FakeAi())
        out = cv.run_pose(tmp_path / "r.mp4", "yolo26depth", tmp_path, spot_xy=(1.0, 2.0))
        assert out.source == "yolo26depth" and calls["args"][2] == (1.0, 2.0)

    def test_yolo3d_mono_without_the_function_gives_a_clear_error(self, tmp_path, monkeypatch):
        class FakeAi:
            pass

        monkeypatch.setattr(cv, "_cmj_ai", lambda: FakeAi())
        with pytest.raises(RuntimeError, match="yolo3d_mono_pose"):
            cv.run_pose(tmp_path / "r.mp4", "yolo3d_mono", tmp_path, calib=_calibration())

    def test_yolo3d_mono_is_dispatched_lazily_and_is_metric(self, tmp_path, monkeypatch):
        seen = {}

        class FakeResult:
            df = pd.DataFrame({"frame_index": [0]})
            source = "yolo3d_mono"
            runtime_s = 4.0
            person_id = None
            sam_dir = None
            notes = ["fake"]
            units = "m"

        class FakeAi:
            def yolo3d_mono_pose(self, roi, workdir, *, calib, spot_xy=None, **kw):
                seen["calib"], seen["spot"], seen["kw"] = calib, spot_xy, kw
                return FakeResult()

        monkeypatch.setattr(cv, "_cmj_ai", lambda: FakeAi())
        calib = _calibration()
        out = cv.run_pose(
            tmp_path / "r.mp4",
            "yolo3d_mono",
            tmp_path,
            spot_xy=(1, 2),
            calib=calib,
            focal_px=1314.0,
            full_video=tmp_path / "full.mp4",
            pose_csv_px="px.csv",
        )
        assert out.units == "m" and seen["calib"] is calib and seen["spot"] == (1, 2)
        assert seen["kw"] == {
            "focal_px": 1314.0,
            "full_video": tmp_path / "full.mp4",
            "pose_csv_px": "px.csv",
        }
        with pytest.raises(ValueError, match="calibration"):
            cv.run_pose(tmp_path / "r.mp4", "yolo3d_mono", tmp_path)
        with pytest.raises(ValueError, match="focal length"):
            cv.run_pose(tmp_path / "r.mp4", "yolo3d_mono", tmp_path, calib=calib)

    def test_units_survive_the_pose_cache(self, tmp_path, monkeypatch):
        video = _write_video(tmp_path / "roi.mp4", 32, 24, 4)
        calls = []

        def fake(roi_video, backend, workdir, *, spot_xy=None, mp_config=None, calib=None, **kw):
            calls.append(1)
            return cv.PoseOutput(
                df=pd.DataFrame({"frame_index": range(4), "nose_y": 1.0}),
                source="yolo3d_mono",
                runtime_s=1.0,
                units="m",
            )

        monkeypatch.setattr(cv, "run_pose", fake)
        focal = (1314.0, "--focal-px")
        assert cv.get_pose(video, "yolo3d_mono", tmp_path / "w", focal=focal).units == "m"
        again = cv.get_pose(video, "yolo3d_mono", tmp_path / "w", focal=focal)
        assert again.cached and again.units == "m" and len(calls) == 1
        # another focal length is another pose: never reused
        assert not cv.get_pose(video, "yolo3d_mono", tmp_path / "w", focal=(1500.0, "x")).cached
        with pytest.raises(ValueError, match="focal length"):
            cv.get_pose(video, "yolo3d_mono", tmp_path / "w2")


class TestSamRunReuse:
    def test_finished_sam_run_is_reused_when_the_stage_reports_failure(self, tmp_path, monkeypatch):
        n = 300
        video = _write_video(tmp_path / "kid_roi.mp4", 32, 24, n)
        work = tmp_path / "work"
        run = work / "kid_roi_sam3" / "kid_roi"  # where SAM 3 really writes its run
        run.mkdir(parents=True)
        (run / "sam_tracks.csv").write_text("frame\n", encoding="utf-8")
        bottom = np.full(n, 984.0)
        bottom[150:200] = 984.0 - 60.0 * np.sin(np.linspace(0, np.pi, 50))
        table = pd.DataFrame({"frame_index": range(n), "bottom_row_px": bottom})
        calls = []

        class FakeAi:
            def sam3_silhouette(self, roi, workdir, *, spot_xy=None, sam_dir=None):
                calls.append(sam_dir)
                if sam_dir is None:
                    raise RuntimeError("SAM 3 stage failed (exit 0)")
                return table, sam_dir

            def silhouette_foot_events(self, bottom_row_px, fps, **kw):
                return {"takeoff_frame": 150, "landing_frame": 199, "flight_time_s": 0.4}

        monkeypatch.setattr(cv, "_cmj_ai", lambda: FakeAi())
        # a run already under the work folder is used straight away
        ev = cv.get_silhouette_events(video, work, 120.0, stem="kid")
        assert calls == [run] and ev["takeoff_frame"] == 150 and ev["provenance"] == "computed"

    def test_other_errors_are_not_swallowed(self, tmp_path, monkeypatch):
        video = _write_video(tmp_path / "kid_roi.mp4", 32, 24, 5)

        class FakeAi:
            def sam3_silhouette(self, *a, **k):
                raise RuntimeError("no SAM 3 person track found")

        monkeypatch.setattr(cv, "_cmj_ai", lambda: FakeAi())
        with pytest.raises(RuntimeError, match="no SAM 3 person"):
            cv.get_silhouette_events(video, tmp_path / "w", 120.0, stem="kid")


class TestMultiPoseChoice:
    def test_nearest_foot_midpoint_to_the_spot_wins(self):
        near = _fake_pose(0.5, 0.9)  # feet at (50, 180) of a 100 x 200 image
        far = _fake_pose(0.1, 0.5)
        assert cv._pick_pose_nearest_spot([far, near], 100, 200, (52.0, 182.0)) == 1
        assert cv._pick_pose_nearest_spot([near, far], 100, 200, (52.0, 182.0)) == 0
        assert cv._pick_pose_nearest_spot([far, near], 100, 200, None) == 0
        assert cv._pick_pose_nearest_spot([far], 100, 200, (1.0, 1.0)) == 0


class TestDepthCheck:
    class FakeAi:
        def __init__(self):
            self.calls = []

        def depth_plane_ratio(self, frame, *, heel_row_px, rod_base_row_px, person_mask=None, **kw):
            self.calls.append((heel_row_px, rod_base_row_px, person_mask))
            return {"ratio": 1.08, "delta_rows": heel_row_px - rod_base_row_px, "note": "fake"}

    def _setup(self, tmp_path, monkeypatch, n=60):
        video = _write_video(tmp_path / "kidSalto_roi.mp4", 64, 96, n)
        ai = self.FakeAi()
        monkeypatch.setattr(cv, "_cmj_ai", lambda: ai)
        calib = _calibration(64, 96, floor=90.0, spot=32.0, mpp=0.02)
        calib.floor_row_px = 973.9
        pose = pd.DataFrame(
            {
                "frame_index": range(n),
                "nose_x": 30.0,
                "nose_y": 10.0,
                "left_foot_index_y": 940.0,
                "right_foot_index_y": 944.0,
            }
        )
        return video, ai, calib, pose

    def test_sole_row_from_the_silhouette_and_rod_row_from_the_calibration(
        self, tmp_path, monkeypatch
    ):
        video, ai, calib, pose = self._setup(tmp_path, monkeypatch)
        work = tmp_path / "work"
        work.mkdir()
        pd.DataFrame({"frame_index": range(60), "bottom_row_px": 984.0}).to_csv(
            work / "silhouette.csv", index=False
        )
        res = cv.get_depth_check(video, pose, calib, work, "mediapipe")
        heel, rod, mask = ai.calls[-1]
        assert heel == 984.0 and rod == pytest.approx(973.9)  # not an approximate 940
        assert res["row_source"] == "silhouette_sole" and res["ratio"] == pytest.approx(1.08)
        assert res["delta_rows"] == pytest.approx(984.0 - 973.9)
        assert mask is not None and mask.shape == (96, 64) and mask.sum() > 0

    def test_fallback_to_foot_index_with_a_note(self, tmp_path, monkeypatch):
        video, ai, calib, pose = self._setup(tmp_path, monkeypatch)
        res = cv.get_depth_check(video, pose, calib, tmp_path / "work", "mediapipe")
        assert ai.calls[-1][0] == pytest.approx(942.0)
        assert res["row_source"] == "foot_index_median" and "foot-index" in res["note"]

    def test_yolo26depth_without_silhouette_says_the_sole_row_is_the_biased_ankle(
        self, tmp_path, monkeypatch
    ):
        video, ai, calib, pose = self._setup(tmp_path, monkeypatch)
        res = cv.get_depth_check(video, pose, calib, tmp_path / "work", "yolo26depth")
        assert ai.calls[-1][0] == pytest.approx(942.0)  # the ratio math is unchanged
        assert res["row_source"] == "ankle (biased)" and "ankle" in res["note"]
        # with a silhouette the sole is the silhouette, whatever the backend
        work = tmp_path / "work2"
        work.mkdir()
        pd.DataFrame({"frame_index": range(60), "bottom_row_px": 984.0}).to_csv(
            work / "silhouette.csv", index=False
        )
        res = cv.get_depth_check(video, pose, calib, work, "yolo26depth")
        assert res["row_source"] == "silhouette_sole"

    def test_cache_is_reused_only_for_the_same_row_source(self, tmp_path, monkeypatch):
        video, ai, calib, pose = self._setup(tmp_path, monkeypatch)
        work = tmp_path / "work"
        cv.get_depth_check(video, pose, calib, work, "mediapipe")
        cv.get_depth_check(video, pose, calib, work, "mediapipe")
        assert len(ai.calls) == 1
        pd.DataFrame({"frame_index": range(60), "bottom_row_px": 984.0}).to_csv(
            work / "silhouette.csv", index=False
        )
        res = cv.get_depth_check(video, pose, calib, work, "mediapipe")  # silhouette now exists
        assert len(ai.calls) == 2 and res["row_source"] == "silhouette_sole"

    def test_no_sole_row_gives_nan(self, tmp_path, monkeypatch):
        video, _ai, calib, pose = self._setup(tmp_path, monkeypatch)
        res = cv.get_depth_check(
            video, pose[["frame_index", "nose_y"]], calib, tmp_path / "work", "mediapipe"
        )
        assert np.isnan(res["ratio"]) and res["row_source"] == "none"

    def test_baseline_rows(self):
        sil = pd.DataFrame(
            {"frame_index": range(60), "bottom_row_px": np.r_[np.full(10, 1.0), np.full(50, 984.0)]}
        )
        pose = pd.DataFrame({"frame_index": range(60), "left_foot_index_y": 940.0})
        assert cv.baseline_heel_row(pose, sil) == (984.0, "silhouette_sole")
        assert cv.baseline_heel_row(pose, None) == (940.0, "foot_index_median")
        assert cv.baseline_heel_row(pose[["frame_index"]], None) == (None, "none")


class TestMediapipeDefaultConfig:
    def test_landmark_names_are_the_33_mediapipe_names(self, synthetic_jump):
        _df, _info, tvj = synthetic_jump
        assert set(cv.MP33_NAMES) == set(tvj._LANDMARK_HEIGHTS_M)
        assert len(cv.MP33_NAMES) == 33 and cv.MP33_NAMES[0] == "nose"

    def test_default_config_is_per_frame_detection_and_valid_toml(self):
        import tomllib

        cfg = tomllib.loads(cv.MEDIAPIPE_CONFIG_TOML)["cmj_mediapipe"]
        assert cfg["running_mode"] == "image" and cfg["model_complexity"] == 2
        assert cfg["num_poses"] == 3 and cfg["version"] == 2

    def test_settings_record_the_default_and_the_override(self, tmp_path):
        out = tmp_path / "o"
        out.mkdir()
        info = cv._mediapipe_settings(out, None)
        assert info["mediapipe_mode"] == "image_per_frame"
        assert info["mediapipe_config_key"] == cv.MEDIAPIPE_CONFIG_KEY
        assert (out / "mediapipe_configuration.toml").read_text(encoding="utf-8") == (
            cv.MEDIAPIPE_CONFIG_TOML
        )
        override = tmp_path / "mine.toml"
        override.write_text("x = 1\n", encoding="utf-8")
        info = cv._mediapipe_settings(out, override)
        assert info["mediapipe_mode"] == "batch_video_mode_override"
        assert info["mediapipe_config_key"].startswith("mediapipe-batch-")
        assert (out / "mediapipe_configuration.toml").read_text(encoding="utf-8") == "x = 1\n"

    def test_missing_override_file_is_an_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="mp-config"):
            cv._check_mp_config(tmp_path / "nope.toml")

    def test_per_frame_process_on_a_blank_video(self, tmp_path):
        model = ROOT / "vaila" / "models" / "pose_landmarker_heavy.task"
        if not model.is_file():
            pytest.skip("MediaPipe heavy model not downloaded")
        video = _write_video(tmp_path / "blank_roi.mp4", 64, 96, 3)
        out = cv._run_mediapipe(video, tmp_path / "work")
        assert out.source == "mediapipe" and len(out.df) == 3
        assert list(out.df.columns[:4]) == ["frame_index", "nose_x", "nose_y", "nose_z"]
        assert out.df.shape[1] == 1 + 3 * 33 and out.df["nose_y"].isna().all()
        assert any("no pose detected" in n for n in out.notes)
        used = (tmp_path / "work" / "mediapipe_configuration_used.toml").read_text(encoding="utf-8")
        assert used == cv.MEDIAPIPE_CONFIG_TOML


# ----------------------------------------------------------------------------
# run_trial end to end with a synthetic pixel jump
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_jump():
    import test_vaila_and_jump as tvj

    df, info = tvj._synthetic_cmj()
    return df, info, tvj


@pytest.fixture
def trial_setup(tmp_path, synthetic_jump, monkeypatch):
    df, info, tvj = synthetic_jump
    video = _write_video(tmp_path / "jumper.mp4", tvj._W, tvj._H, 3, fps=tvj._FPS)
    calib = _calibration(tvj._W, tvj._H, mpp=tvj._MPP, floor=tvj._FLOOR_ROW, spot=tvj._SPOT_X)
    trial = cv.Trial(
        video=video,
        stem="jumper",
        mass_kg=30.0,
        fps=tvj._FPS,
        fps_source="sheet",
        mass_source="sheet",
    )
    calls = []

    def fake_pose(roi_video, backend, workdir, *, spot_xy=None, mp_config=None, calib=None, **kw):
        calls.append((backend, spot_xy))
        return cv.PoseOutput(df=df.copy(), source=backend, runtime_s=2.0, notes=["synthetic"])

    monkeypatch.setattr(cv, "run_pose", fake_pose)
    opts = tvj.vaj._jump_phase_options_from_cfg({"foot_event_refine": True})
    return {
        "trial": trial,
        "calib": calib,
        "info": info,
        "tvj": tvj,
        "calls": calls,
        "opts": opts,
        "tmp": tmp_path,
    }


class TestRunTrial:
    def _run(self, setup, name="out", **kwargs):
        with cv._light_rendering():
            return cv.run_trial(
                setup["trial"],
                setup["calib"],
                out_dir=setup["tmp"] / name,
                phase_options=setup["opts"],
                **kwargs,
            )

    def test_vertical_reference_recovers_the_known_rise_and_gravity(self, trial_setup):
        row = self._run(trial_setup)
        assert row["athlete"] == "jumper" and row["backend"] == "mediapipe"
        assert row["scale_mode"] == "vertical_reference" and row["roi_method"] == "identity"
        assert row["fps_source"] == "sheet" and row["pose_runtime_s"] == pytest.approx(2.0)
        assert row["height_com_takeoff_ref_m"] == pytest.approx(0.20, abs=0.03)
        assert row["gravity_check_ratio"] == pytest.approx(1.0, abs=0.15)
        assert row["meters_per_pixel"] == pytest.approx(0.0029, rel=0.01)
        assert row["depth_check"] == "off" and not row["depth_applied"]
        assert (trial_setup["tmp"] / "out" / "jumper_mediapipe_pixel.csv").is_file()
        assert list((trial_setup["tmp"] / "out" / "engine").glob("*_jump_results_*.csv"))

    def test_pose_is_cached_between_trials(self, trial_setup, synthetic_jump, monkeypatch):
        df, _info, tvj = synthetic_jump
        # the cache is only valid when the table has one row per video frame
        monkeypatch.setattr(cv, "video_geometry", lambda p: (tvj._W, tvj._H, tvj._FPS, len(df)))
        self._run(trial_setup, "a")
        self._run(trial_setup, "a")
        assert len(trial_setup["calls"]) == 1  # cache hit on the second call
        self._run(trial_setup, "a", use_cache=False)
        assert len(trial_setup["calls"]) == 2

    def test_imported_pose_is_used_and_recorded(self, trial_setup, synthetic_jump, monkeypatch):
        df, _info, tvj = synthetic_jump
        imp = trial_setup["tmp"] / "imp" / "jumper"
        imp.mkdir(parents=True)
        df.to_csv(imp / "mediapipe_mp33.csv", index=False)
        monkeypatch.setattr(cv, "video_geometry", lambda p: (tvj._W, tvj._H, tvj._FPS, len(df)))
        monkeypatch.setattr(
            cv, "run_pose", lambda *a, **k: pytest.fail("the imported pose must be used")
        )
        row = self._run(trial_setup, "imp", import_dir=trial_setup["tmp"] / "imp")
        assert row["pose_provenance"] == "imported"
        assert row["height_com_takeoff_ref_m"] == pytest.approx(0.20, abs=0.03)

    def test_metric_pose_goes_to_the_engine_as_metric_without_the_pole(
        self, trial_setup, monkeypatch
    ):
        df = pd.DataFrame({"frame_index": range(5), "nose_x": 0.1, "nose_y": 1.5})
        seen_pose = {}

        def fake_pose(roi, backend, workdir, *, spot_xy=None, mp_config=None, calib=None, **kw):
            if backend == "yolo3d_mono":
                seen_pose.update(kw)
                return cv.PoseOutput(
                    df=df,
                    source=backend,
                    runtime_s=1.0,
                    units="m",
                    meta={"source": "monocular_depth", "depth_model": "yolo26x-depth.pt"},
                )
            return cv.PoseOutput(df=df.copy(), source=backend, runtime_s=2.0)

        monkeypatch.setattr(cv, "run_pose", fake_pose)
        vaj = cv._vaj()
        seen = {}

        def fake_engine(csv, out, **kw):
            if kw["coords"] == "pixel":  # the 2D MediaPipe feet that give the events
                pd.DataFrame(
                    [{"takeoff_frame_foot_contact": 2, "landing_frame_foot_contact": 4}]
                ).to_csv(Path(out) / "px_jump_results_1.csv", index=False)
                return True
            seen.update(kw)
            pd.DataFrame([{"height_com_takeoff_ref_m": 0.2}]).to_csv(
                Path(out) / "x_jump_results_1.csv", index=False
            )
            return True

        monkeypatch.setattr(vaj, "process_mediapipe_data", fake_engine)
        row = self._run(
            trial_setup,
            "metric",
            backend="yolo3d_mono",
            depth_check="report",
            focal=cv.FocalSpec(focal_px=1314.0),
        )
        assert seen["coords"] == "metric"
        assert seen["scale"]["source"] == "monocular_depth"
        assert seen["scale"]["focal_px"] == 1314.0 and seen["scale"]["focal_source"] == "--focal-px"
        assert seen["context"] == {"mass_kg": 30.0, "fps": pytest.approx(trial_setup["trial"].fps)}
        # the uncropped video and the MediaPipe pose of the ROI are handed over
        assert seen_pose["full_video"] == trial_setup["trial"].video
        assert isinstance(seen_pose["pose_csv_px"], pd.DataFrame)
        assert seen_pose["focal_px"] == 1314.0
        assert row["scale_mode"] == "monocular_3d" and "already metric" in row["notes"]
        assert row["height_method_m"] == pytest.approx(0.2)
        assert row["focal_px"] == 1314.0 and row["focal_source"] == "--focal-px"
        assert row["height_label"] == "monocular estimate"
        assert seen["foot_events"]["takeoff_frame"] == 2
        assert row["foot_events_source"] == cv.MONO_PIXEL_EVENTS_SOURCE

    def test_monocular_keypoint_contacts_come_from_the_clean_2d_pixel_feet(
        self, trial_setup, monkeypatch
    ):
        """The metric 3D feet are noisy in depth (events 781/1002 vs 830/880 on the real
        jump): the events must be read on the 2D MediaPipe pose, never on the metric feet."""
        n = 8
        metric_df = pd.DataFrame({"frame_index": range(n), "nose_x": 0.1, "nose_y": 1.5})
        px_df = pd.DataFrame({"frame_index": range(n), "nose_x": 300.0, "nose_y": 100.0})

        def fake_pose(roi, backend, workdir, *, spot_xy=None, mp_config=None, calib=None, **kw):
            if backend == "yolo3d_mono":
                return cv.PoseOutput(
                    df=metric_df, source=backend, runtime_s=1.0, units="m", meta={"source": "m"}
                )
            return cv.PoseOutput(df=px_df.copy(), source=backend, runtime_s=2.0)

        monkeypatch.setattr(cv, "run_pose", fake_pose)
        vaj = cv._vaj()
        calls = []

        def fake_engine(csv, out, **kw):
            calls.append((Path(csv).name, kw["coords"], kw["scale"], kw.get("foot_events")))
            if kw["coords"] == "pixel":
                row = {"takeoff_frame_foot_contact": 3, "landing_frame_foot_contact": 6}
            else:
                # what a noisy metric foot would have given: far-off events
                row = {
                    "height_com_takeoff_ref_m": 0.25,
                    "takeoff_frame_foot_contact": kw["foot_events"]["takeoff_frame"],
                    "landing_frame_foot_contact": kw["foot_events"]["landing_frame"],
                }
            pd.DataFrame([row]).to_csv(Path(out) / "x_jump_results_1.csv", index=False)
            return True

        monkeypatch.setattr(vaj, "process_mediapipe_data", fake_engine)
        row = self._run(
            trial_setup, "monoev", backend="yolo3d_mono", focal=cv.FocalSpec(focal_px=1314.0)
        )
        pixel_call = next(c for c in calls if c[1] == "pixel")
        metric_call = next(c for c in calls if c[1] == "metric")
        assert pixel_call[0].endswith("_mediapipe_pixel.csv")
        assert pixel_call[2]["meters_per_pixel"] == pytest.approx(0.0029, rel=0.01)  # the pole
        assert pixel_call[3] is None  # the engine's own foot logic, nothing injected
        assert metric_call[3]["takeoff_frame"] == 3 and metric_call[3]["landing_frame"] == 6
        assert metric_call[3]["source"] == cv.MONO_PIXEL_EVENTS_SOURCE
        assert row["foot_events_source"] == cv.MONO_PIXEL_EVENTS_SOURCE
        assert row["takeoff_frame_foot_contact"] == 3

    def test_monocular_without_a_flight_on_the_pixel_feet_is_an_error_not_a_switch(
        self, trial_setup, monkeypatch
    ):
        metric_df = pd.DataFrame({"frame_index": range(5), "nose_x": 0.1, "nose_y": 1.5})

        def fake_pose(roi, backend, workdir, **kw):
            units = "m" if backend == "yolo3d_mono" else "px"
            return cv.PoseOutput(
                df=metric_df.copy(), source=backend, runtime_s=1.0, units=units, meta={}
            )

        monkeypatch.setattr(cv, "run_pose", fake_pose)
        vaj = cv._vaj()

        def no_flight(csv, out, **kw):
            pd.DataFrame([{"height_com_takeoff_ref_m": 0.0}]).to_csv(
                Path(out) / "x_jump_results_1.csv", index=False
            )
            return True

        monkeypatch.setattr(vaj, "process_mediapipe_data", no_flight)
        with pytest.raises(RuntimeError, match="no flight found on the 2D MediaPipe feet"):
            self._run(
                trial_setup, "noflight", backend="yolo3d_mono", focal=cv.FocalSpec(focal_px=1314.0)
            )

    def test_monocular_is_refused_without_a_focal_length(self, trial_setup):
        with pytest.raises(ValueError, match="focal length"):
            self._run(trial_setup, "nofocal", backend="yolo3d_mono")

    def test_row_has_the_report_columns(self, trial_setup):
        row = self._run(trial_setup, "cols")
        assert row["height_method_m"] == pytest.approx(row["height_com_takeoff_ref_m"])
        assert row["height_flight_check_m"] == pytest.approx(row["height_foot_contact_method_m"])
        assert row["check_diff_cm"] == pytest.approx(
            100 * (row["height_method_m"] - row["height_flight_check_m"])
        )
        assert "QC only" in row["gravity_qc_label"]

    def test_pose_spot_is_the_calibration_spot(self, trial_setup):
        self._run(trial_setup, "spot")
        _backend, spot = trial_setup["calls"][0]
        assert spot == (
            pytest.approx(trial_setup["tvj"]._SPOT_X),
            pytest.approx(trial_setup["tvj"]._FLOOR_ROW),
        )

    def test_sam3_contacts_override_the_keypoint_events(self, trial_setup, monkeypatch):
        info = trial_setup["info"]
        captured = {}

        def fake_events(roi, workdir, fps, *, spot_xy=None, use_cache=True, **kw):
            captured["fps"] = fps
            return {
                "takeoff_frame": info["takeoff_frame"],
                "landing_frame": info["landing_frame"],
                "source": "fake_silhouette",
            }

        monkeypatch.setattr(cv, "get_silhouette_events", fake_events)
        row = self._run(trial_setup, "sam3", contacts="sam3")
        assert row["contacts"] == "sam3" and row["foot_events_source"] == "fake_silhouette"
        assert captured["fps"] == pytest.approx(trial_setup["trial"].fps)
        flight = (info["landing_frame"] - info["takeoff_frame"]) / trial_setup["trial"].fps
        assert row["flight_time_foot_contact_s"] == pytest.approx(flight, abs=0.02)

    def test_yolo26depth_keypoint_contacts_are_not_plausible_and_say_why(
        self, trial_setup, monkeypatch
    ):
        monkeypatch.setattr(cv, "mediapipe_config_key", lambda *_a, **_k: "default")
        row = self._run(trial_setup, "ankle", backend="yolo26depth", contacts="keypoints")
        assert row["height_qc_status"] == "manual_review"
        assert row["height_qc_recommended_status"] == "manual_review"
        assert row["foot_events_source"] == cv.ANKLE_EVENTS_SOURCE
        assert "no toe point" in row["foot_events_source"]
        assert "--contacts sam3" in row["height_qc_note"]
        assert "--contacts sam3" in row["contacts_warning"]
        assert "plausible" not in str(row["height_qc_status"])
        # the other methods and sam3 contacts keep the engine verdict
        other = self._run(trial_setup, "pole", backend="mediapipe", contacts="keypoints")
        assert other["height_qc_status"] == "plausible"
        assert other["foot_events_source"] == "keypoints"
        assert "contacts_warning" not in other
        text = cv.format_trial_table([row])
        assert "manual_review" in text and cv.ANKLE_EVENTS_WARNING in text
        assert cv.ANKLE_EVENTS_WARNING not in cv.format_trial_table([other])

    def test_yolo26depth_with_sam3_contacts_keeps_the_engine_verdict(
        self, trial_setup, monkeypatch
    ):
        info = trial_setup["info"]
        monkeypatch.setattr(
            cv,
            "get_silhouette_events",
            lambda *a, **k: {
                "takeoff_frame": info["takeoff_frame"],
                "landing_frame": info["landing_frame"],
                "source": "fake_silhouette",
            },
        )
        row = self._run(trial_setup, "ankle_sam", backend="yolo26depth", contacts="sam3")
        assert row["height_qc_status"] == "plausible"
        assert row["foot_events_source"] == "fake_silhouette"

    def test_apply_ankle_review_only_downgrades_plausible_statuses(self):
        for before, after in (
            ("plausible", "manual_review"),
            ("very_high_plausible", "manual_review"),
            ("probable_error", "probable_error"),
            ("calibration_error", "calibration_error"),
        ):
            row = {"height_qc_status": before, "height_qc_recommended_status": before}
            cv.apply_ankle_contacts_review(row)
            assert row["height_qc_status"] == after
            assert row["height_qc_recommended_status"] == after
            assert "--contacts sam3" in row["height_qc_note"]

    def test_contacts_hint_text(self):
        assert "ankle" in cv.contacts_hint_text("yolo26depth", "keypoints")
        assert cv.contacts_hint_text("yolo26depth", "sam3") == ""
        assert cv.contacts_hint_text("mediapipe", "keypoints") == ""

    def test_depth_report_records_and_apply_corrects_the_scale(self, trial_setup, monkeypatch):
        monkeypatch.setattr(
            cv,
            "get_depth_check",
            lambda *a, **k: {"ratio": 1.10, "delta_rows": 30.0, "note": "fake depth"},
        )
        report = self._run(trial_setup, "rep", depth_check="report")
        assert report["depth_ratio"] == pytest.approx(1.10) and report["depth_applied"] is False
        assert report["meters_per_pixel"] == pytest.approx(0.0029, rel=0.01)
        apply = self._run(trial_setup, "app", depth_check="apply")
        assert apply["depth_applied"] is True
        assert apply["meters_per_pixel"] == pytest.approx(0.0029 * 1.10, rel=0.01)
        assert apply["depth_note"] == "fake depth"

    def test_unavailable_depth_does_not_change_the_scale(self, trial_setup, monkeypatch):
        monkeypatch.setattr(
            cv, "get_depth_check", lambda *a, **k: {"ratio": float("nan"), "note": "no floor"}
        )
        row = self._run(trial_setup, "nan", depth_check="apply")
        assert row["depth_applied"] is False
        assert row["meters_per_pixel"] == pytest.approx(0.0029, rel=0.01)
        assert "not corrected" in row["notes"]

    def test_shank_scale_is_a_comparison_only_mode(self, trial_setup):
        row = self._run(trial_setup, "shank", scale_mode="shank", depth_check="report")
        assert row["scale_mode"] == "shank"
        assert row["scale_method"] == "shank"
        assert "ignored with the shank scale" in row["notes"]

    def test_missing_mass_needs_a_default(self, trial_setup):
        trial_setup["trial"].mass_kg = None
        with pytest.raises(ValueError, match="no body mass"):
            self._run(trial_setup, "nomass")
        row = self._run(trial_setup, "withmass", default_mass_kg=33.0)
        assert row["mass_kg"] == 33.0 and row["mass_source"] == "default"

    def test_missing_fps_and_bad_options(self, trial_setup):
        with pytest.raises(ValueError, match="unknown contacts"):
            self._run(trial_setup, "b1", contacts="radar")
        with pytest.raises(ValueError, match="unknown depth check"):
            self._run(trial_setup, "b2", depth_check="maybe")
        with pytest.raises(ValueError, match="scale_mode"):
            self._run(trial_setup, "b3", scale_mode="magic")
        trial_setup["trial"].fps = None
        with pytest.raises(ValueError, match="frame rate"):
            self._run(trial_setup, "b4")

    def test_results_hold_no_personal_fields(self, trial_setup):
        row = self._run(trial_setup, "priv")
        assert SECRET not in json.dumps(row, default=str)
        assert not [
            k for k in row if any(s in k for s in ("nome", "cpf", "email", "whatsapp", "documento"))
        ]


class TestBatch:
    def test_run_batch_end_to_end(self, trial_setup, monkeypatch):
        tmp = trial_setup["tmp"]
        folder = tmp / "batch"
        folder.mkdir()
        shutil.copy2(trial_setup["trial"].video, folder / "jumper.mp4")
        shutil.copy2(trial_setup["trial"].video, folder / "nomass.mp4")
        _write_video(folder / "calib_rod.mp4", trial_setup["tvj"]._W, trial_setup["tvj"]._H, 2)
        _write_sheet_csv(
            folder,
            [
                {
                    "sample_id": "jumper",
                    "video_mp4": "jumper.mp4",
                    "massa_corporal_kg": "30,0",
                    "video_fps": "119,88",
                    "nome_completo": SECRET,
                }
            ],
        )
        trial_setup["calib"].save_toml(folder / cv.CALIB_TOML_NAME)
        with cv._light_rendering():
            report = cv.run_batch(folder, output=tmp / "o", phase_options=trial_setup["opts"])
        out = report.parent
        assert (
            out.name.startswith("processed_cmj_video_") and report.name == "cmj_video_report.html"
        )
        page = report.read_text(encoding="utf-8")
        assert "jumper" in page and "QC only" in page and "team_jump_report_" in page
        assert (out / cv.CALIB_TOML_NAME).is_file() and (out / "cmj_video_settings.toml").is_file()
        res = pd.read_csv(out / "cmj_video_results.csv")
        assert set(res["athlete"]) == {"jumper", "nomass"}
        assert res.set_index("athlete").loc["jumper", "status"] == "ok"
        assert str(res.set_index("athlete").loc["nomass", "status"]).startswith(
            "error: no body mass"
        )
        assert SECRET not in (out / "cmj_video_results.csv").read_text(encoding="utf-8")
        assert list(out.glob("team_jump_results_*.csv"))

    def test_compare_end_to_end_skips_a_failing_backend(self, trial_setup, monkeypatch):
        tmp = trial_setup["tmp"]
        folder = tmp / "cmpfolder"
        folder.mkdir()
        shutil.copy2(trial_setup["trial"].video, folder / "jumper.mp4")
        _write_sheet_csv(
            folder, [{"sample_id": "jumper", "video_mp4": "jumper.mp4", "massa_corporal_kg": "30"}]
        )
        trial_setup["calib"].save_toml(folder / cv.CALIB_TOML_NAME)
        good = cv.run_pose

        def flaky(roi_video, backend, workdir, *, spot_xy=None, mp_config=None, calib=None, **kw):
            if backend == "sapiens2":
                raise RuntimeError("no GPU for the test")
            return good(
                roi_video, backend, workdir, spot_xy=spot_xy, mp_config=mp_config, calib=calib, **kw
            )

        monkeypatch.setattr(cv, "run_pose", flaky)
        monkeypatch.setattr(
            cv, "get_depth_check", lambda *a, **k: {"ratio": 1.0, "delta_rows": 0.0, "note": "n"}
        )
        page = cv.compare(
            folder,
            backends=("mediapipe", "sapiens2"),
            contacts=("keypoints",),
            scales=("shank", "vertical_reference", "vertical_reference+depth"),
            output=tmp / "co",
            phase_options=trial_setup["opts"],
        )
        out = page.parent
        rows = pd.read_csv(out / "cmj_backend_comparison.csv")
        assert len(rows) == 6  # 1 video x 2 backends x 1 contact x 3 scales
        ok = rows[rows["backend"] == "mediapipe"]
        assert ok["ok"].all()
        vref = ok[ok["scale"] != "shank"]  # the shank scale of a synthetic skeleton is arbitrary
        assert vref["g_ratio"].between(0.7, 1.3).all()
        failed = rows[rows["backend"] == "sapiens2"]
        assert (~failed["ok"]).all() and failed["status"].str.contains("no GPU").all()
        text = page.read_text(encoding="utf-8")
        assert "mediapipe | keypoints" in text and "ecommended" not in text
        assert (out / "work" / "jumper" / "pose_mediapipe.csv").is_file()
        assert list((out / "runs").glob("mediapipe__keypoints__shank/jumper/engine/*results*.csv"))

    def test_light_rendering_restores_the_engine(self):
        vaj = cv._vaj()
        before = vaj.generate_jump_plots
        with cv._light_rendering():
            assert vaj.generate_jump_plots is not before
            assert vaj.generate_jump_plots() == []
        assert vaj.generate_jump_plots is before

    def test_missing_calibration_gives_instructions(self, folder):
        with pytest.raises(FileNotFoundError, match="Calibrate first"):
            cv.run_batch(folder)

    def test_empty_folder(self, folder, tmp_path):
        _calibration().save_toml(folder / cv.CALIB_TOML_NAME)
        with pytest.raises(RuntimeError, match="no jump videos"):
            cv.run_batch(folder, output=tmp_path / "o")


# ----------------------------------------------------------------------------
# comparison: it only tabulates, the method is the user's choice
# ----------------------------------------------------------------------------
def _row(backend, contacts, scale, video, com, flight, g=9.7, ok=True, runtime=1.0):
    return {
        "video": video,
        "backend": backend,
        "contacts": contacts,
        "scale": scale,
        "combo": cv.combo_label(backend, contacts, scale),
        "ok": ok,
        "height_com_takeoff_ref_m": com if ok else float("nan"),
        "height_foot_contact_method_m": flight if ok else float("nan"),
        "height_diff_cm": (com - flight) * 100 if ok else float("nan"),
        "height_abs_diff_m": abs(com - flight) if ok else float("nan"),
        "g_measured": g if ok else float("nan"),
        "pose_runtime_s": runtime,
        "engine_runtime_s": 5.0,
    }


class TestComparisonTable:
    def test_no_ranking_or_winner_api_is_left(self):
        for name in ("decide_default", "improvement_notes", "G_TIE_TOLERANCE"):
            assert not hasattr(cv, name)

    def test_summary_is_one_row_per_combination_with_medians(self):
        rows = []
        for v, com in (("a", 0.20), ("b", 0.22), ("c", 0.60)):
            rows.append(_row("mediapipe", "keypoints", "vertical_reference", v, com, com - 0.01))
            rows.append(_row("sapiens2", "sam3", "vertical_reference", v, 0.2, 0.2, ok=v != "c"))
        s = cv.summarize_comparison(rows).set_index("combo")
        mp = s.loc["mediapipe | keypoints | vertical_reference"]
        assert mp["n_ok"] == 3 and mp["median_com_height_m"] == pytest.approx(0.22)
        assert mp["median_flight_height_m"] == pytest.approx(0.21)
        assert mp["median_height_diff_cm"] == pytest.approx(1.0)
        assert mp["median_g_measured_m_s2"] == pytest.approx(9.7)
        sp = s.loc["sapiens2 | sam3 | vertical_reference"]
        assert sp["n_ok"] == 2 and sp["n_total"] == 3
        assert not any("rank" in c or "winner" in c or "best" in c for c in s.columns)

    def test_empty(self):
        assert cv.summarize_comparison([]).empty

    def test_comparison_row_and_html_have_no_recommendation(self, tmp_path):
        trial = cv.Trial(video=tmp_path / "a.mp4", stem="a", mass_kg=30.0, fps=120.0)
        ok = cv._comparison_row(
            trial,
            "mediapipe",
            "keypoints",
            "vertical_reference",
            {
                "gravity_check_ratio": 0.9,
                "gravity_check_g_measured_m_s2": 8.8,
                "height_com_takeoff_ref_m": 0.25,
                "height_foot_contact_method_m": 0.22,
                "height_qc_status": "ok",
                "runtime_s": 3.0,
            },
            None,
            4.0,
        )
        assert ok["height_diff_cm"] == pytest.approx(3.0)
        assert ok["height_abs_diff_m"] == pytest.approx(0.03) and ok["g_measured"] == 8.8
        assert "g_abs_dev" not in ok
        bad = cv._comparison_row(trial, "sam3d", "sam3", "shank", None, "no GPU <b>", float("nan"))
        assert bad["status"] == "error: no GPU <b>" and bad["ok"] is False
        rows = [ok, bad]
        page = tmp_path / "cmp.html"
        cv.write_comparison_html(
            page, rows, cv.summarize_comparison(rows), {"folder": "f", "calibration": "c"}
        )
        text = page.read_text(encoding="utf-8")
        assert "&lt;b&gt;" in text and "QC only" in text and "9.81" in text
        low = text.lower()
        for word in ("recommended", "winner", "best", "default"):
            assert word not in low


class TestRunReport:
    ROW = {
        "athlete": "kidSalto",
        "height_com_takeoff_ref_m": 0.2123,
        "height_foot_contact_method_m": 0.2,
        "gravity_check_g_measured_m_s2": 9.2,
        "height_qc_status": "plausible",
    }

    def test_report_fields(self):
        f = cv.report_fields(self.ROW)
        assert f["height_method_m"] == pytest.approx(0.2123)
        assert f["height_flight_check_m"] == pytest.approx(0.2)
        assert f["check_diff_cm"] == pytest.approx(1.23)
        assert f["gravity_qc_g_measured_m_s2"] == 9.2
        assert f["gravity_qc_ratio"] == pytest.approx(9.2 / 9.81)
        assert "QC only" in f["gravity_qc_label"] and "9.81" in f["gravity_qc_label"]
        empty = cv.report_fields({})
        assert np.isnan(empty["check_diff_cm"]) and np.isnan(empty["gravity_qc_ratio"])

    def test_terminal_table_and_html(self, tmp_path):
        rows = [
            {**self.ROW, **cv.report_fields(self.ROW)},
            {"athlete": "badSalto", "status": "error: boom"},
        ]
        table = cv.format_trial_table(rows)
        assert "kidSalto" in table and "0.212" in table and "+1.2" in table
        assert "QC only" in table and "error: boom" in table
        page = tmp_path / "r.html"
        cv.write_run_report(
            page,
            rows,
            {
                "method": "mediapipe",
                "contacts": "keypoints",
                "meters_per_pixel": 0.00225,
                "team_report": "team.html",
            },
        )
        text = page.read_text(encoding="utf-8")
        assert "kidSalto" in text and "+1.2" in text and "QC only" in text
        assert "team.html" in text and "error: boom" in text
        assert "pole" in text and "check" in text

    def test_nothing_suggests_changing_g(self):
        source = Path(cv.__file__).read_text(encoding="utf-8").lower()
        for phrase in ("rescale from g", "correct g", "adjust g", "set g", "fit g to"):
            assert phrase not in source
        assert cv.G_FIXED_M_S2 == 9.81


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
class TestCli:
    def test_argv_built_by_vaila_and_jump_mode_5(self, monkeypatch, tmp_path):
        seen = {}
        monkeypatch.setattr(
            cv, "run_batch", lambda folder, **kw: seen.update(folder=folder, **kw) or Path("r.html")
        )
        assert cv.main(["run", "-i", "/data/jumps"]) == 0
        assert seen["folder"] == "/data/jumps"
        assert seen["calib_path"] is None and seen["output"] is None
        assert seen["backend"] == "mediapipe" and seen["contacts"] == "keypoints"
        assert seen["depth_check"] == "off" and seen["use_cache"] is True
        assert cv.main(["run", "-i", "/d", "-o", "/out", "--calib", "/c.toml"]) == 0
        assert seen["output"] == "/out" and seen["calib_path"] == "/c.toml"

    def test_vaila_and_jump_cli_passes_exactly_that_to_cmj_video(self, monkeypatch, tmp_path):
        import runpy

        captured = {}
        monkeypatch.setattr(cv, "main", lambda argv=None: captured.update(argv=argv) or 0)
        monkeypatch.syspath_prepend(str(ROOT / "vaila"))  # standalone imports of the script
        monkeypatch.setitem(sys.modules, "cmj_video", cv)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "vaila_and_jump.py",
                "-d",
                "5",
                "-i",
                str(tmp_path),
                "-o",
                str(tmp_path / "o"),
                "-c",
                "calib.toml",
            ],
        )
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(str(ROOT / "vaila" / "vaila_and_jump.py"), run_name="__main__")
        assert exc.value.code == 0
        assert captured["argv"] == [
            "run",
            "-i",
            str(tmp_path),
            "-o",
            str(tmp_path / "o"),
            "--calib",
            "calib.toml",
        ]
        args = cv._build_parser().parse_args(captured["argv"])
        assert args.command == "run" and args.calib == "calib.toml"

    def test_run_options(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(cv, "run_batch", lambda folder, **kw: seen.update(kw) or Path("r.html"))
        argv = [
            "run",
            "-i",
            "d",
            "--backend",
            "sam3d",
            "--contacts",
            "sam3",
            "--depth-check",
            "apply",
            "--default-mass",
            "31,5".replace(",", "."),
            "--no-cache",
        ]
        assert cv.main(argv) == 0
        assert (
            seen["backend"] == "sam3d"
            and seen["contacts"] == "sam3"
            and seen["depth_check"] == "apply"
        )
        assert seen["default_mass_kg"] == pytest.approx(31.5) and seen["use_cache"] is False

    def test_mp_config_option(self, monkeypatch, tmp_path):
        seen = {}
        monkeypatch.setattr(cv, "run_batch", lambda folder, **kw: seen.update(kw) or Path("r.html"))
        cv.main(["run", "-i", "d"])
        assert seen["mp_config"] is None
        cv.main(["run", "-i", "d", "--mp-config", str(tmp_path / "m.toml")])
        assert seen["mp_config"] == str(tmp_path / "m.toml")
        monkeypatch.setattr(
            cv, "compare", lambda folder, **kw: seen.update(cmp=kw) or Path("c.html")
        )
        cv.main(["compare", "-i", "d", "--mp-config", "x.toml"])
        assert seen["cmp"]["mp_config"] == "x.toml"

    def test_pose_cache_dir_option(self, monkeypatch, tmp_path):
        seen = {}
        monkeypatch.setattr(cv, "run_batch", lambda folder, **kw: seen.update(kw) or Path("r.html"))
        cv.main(["run", "-i", "d"])
        assert seen["pose_cache_dir"] is None
        cv.main(["run", "-i", "d", "--pose-cache-dir", str(tmp_path)])
        assert seen["pose_cache_dir"] == str(tmp_path)
        monkeypatch.setattr(
            cv, "compare", lambda folder, **kw: seen.update(cmp=kw) or Path("c.html")
        )
        cv.main(["compare", "-i", "d", "--pose-cache-dir", "pc", "--backends", "yolo26depth"])
        assert seen["cmp"]["pose_cache_dir"] == "pc" and seen["cmp"]["backends"] == ("yolo26depth",)

    def test_missing_pose_cache_dir_is_an_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="pose-cache-dir"):
            cv._check_pose_cache_dir(tmp_path / "nope")
        assert cv._check_pose_cache_dir(None) is None

    def test_compare_options(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(
            cv, "compare", lambda folder, **kw: seen.update(folder=folder, **kw) or Path("c.html")
        )
        assert cv.main(["compare", "-i", "d"]) == 0
        assert seen["backends"] == cv.POLE_BACKENDS and seen["contacts"] == cv.CONTACT_SOURCES
        assert seen["scales"] == cv.DEFAULT_COMPARE_SCALES and seen["light"] is True
        argv = [
            "compare",
            "-i",
            "d",
            "--backends",
            "mediapipe,sapiens2",
            "--contacts",
            "keypoints",
            "--scales",
            "shank,vertical_reference+depth",
            "--full-rendering",
        ]
        assert cv.main(argv) == 0
        assert seen["backends"] == ("mediapipe", "sapiens2") and seen["contacts"] == ("keypoints",)
        assert seen["scales"] == ("shank", "vertical_reference+depth") and seen["light"] is False

    def test_invalid_values_exit_nonzero(self, monkeypatch, capsys):
        monkeypatch.setattr(cv, "compare", lambda *a, **k: Path("c.html"))
        assert cv.main(["compare", "-i", "d", "--backends", "mediapipe,alexnet"]) == 1
        assert "alexnet" in capsys.readouterr().err
        with pytest.raises(SystemExit):
            cv.main(["run", "-i", "d", "--backend", "alexnet"])
        with pytest.raises(SystemExit):
            cv.main([])

    def test_errors_become_exit_code_1(self, monkeypatch, capsys):
        def boom(*a, **k):
            raise FileNotFoundError("calibration not found: x")

        monkeypatch.setattr(cv, "run_batch", boom)
        assert cv.main(["run", "-i", "d"]) == 1
        assert "calibration not found" in capsys.readouterr().err

    def test_calibrate_delegates_to_cmj_calibration(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(cv, "calibration_main", lambda argv: seen.update(argv=argv) or 0)
        assert (
            cv.main(["calibrate", "-i", "calib.mp4", "--points", "1,2;3,4", "--distance", "1"]) == 0
        )
        assert seen["argv"] == ["-i", "calib.mp4", "--points", "1,2;3,4", "--distance", "1"]

    def test_result_marker_is_printed(self, monkeypatch, capsys):
        monkeypatch.setattr(cv, "run_batch", lambda *a, **k: Path("/x/report.html"))
        cv.main(["run", "-i", "d"])
        assert f"{cv.RESULT_MARKER} /x/report.html" in capsys.readouterr().out

    def test_module_runs_as_a_script_and_shows_help(self):
        proc = subprocess.run(
            [sys.executable, "-m", "vaila.cmj_video", "run", "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0 and "--depth-check" in proc.stdout


class TestMonocularFocal:
    def test_spec_from_the_cli_values(self, tmp_path):
        assert cv.make_focal_spec(None, None, False) is None
        assert cv.make_focal_spec(1314.0) == cv.FocalSpec(focal_px=1314.0)
        assert cv.make_focal_spec(focal_from_pole=True) == cv.FocalSpec(from_pole=True)
        toml = tmp_path / "cam_intrinsics.toml"
        toml.write_text("fx = 1300.0\n", encoding="utf-8")
        assert cv.make_focal_spec(None, str(toml)) == cv.FocalSpec(intrinsics_toml=toml)
        with pytest.raises(ValueError, match="positive"):
            cv.make_focal_spec(-5)
        with pytest.raises(FileNotFoundError, match="intrinsics-toml"):
            cv.make_focal_spec(None, str(tmp_path / "nope.toml"))

    def test_intrinsics_fx_flat_and_nested(self, tmp_path):
        flat = tmp_path / "a.toml"
        flat.write_text("fx = 1314.5\nfy = 1310.0\ncx = 960\ncy = 540\n", encoding="utf-8")
        nested = tmp_path / "b.toml"
        nested.write_text("[camera]\nfx = 1200.0\nfy = 1201.0\n", encoding="utf-8")
        bad = tmp_path / "c.toml"
        bad.write_text("fy = 10\n", encoding="utf-8")
        assert cv.read_intrinsics_fx(flat) == 1314.5
        assert cv.read_intrinsics_fx(nested) == 1200.0
        with pytest.raises(ValueError, match="fx"):
            cv.read_intrinsics_fx(bad)

    def test_priority_focal_px_then_intrinsics_then_pole(self, tmp_path, monkeypatch):
        toml = tmp_path / "i.toml"
        toml.write_text("fx = 1300.0\n", encoding="utf-8")
        calib = _calibration(mpp=0.002)
        monkeypatch.setattr(cv, "focal_from_pole", lambda *a, **k: 770.0)
        both = cv.FocalSpec(focal_px=1000.0, intrinsics_toml=toml, from_pole=True)
        assert cv.resolve_focal(both, "r.mp4", calib, tmp_path) == (1000.0, "--focal-px")
        no_px = cv.FocalSpec(intrinsics_toml=toml, from_pole=True)
        assert cv.resolve_focal(no_px, "r.mp4", calib, tmp_path) == (
            1300.0,
            "intrinsics TOML (i.toml)",
        )
        pole = cv.resolve_focal(cv.FocalSpec(from_pole=True), "r.mp4", calib, tmp_path)
        assert pole == (770.0, "pole (not independent)")
        for spec in (None, cv.FocalSpec()):
            with pytest.raises(ValueError, match="--focal-px, --intrinsics-toml"):
                cv.resolve_focal(spec, "r.mp4", calib, tmp_path)

    def test_focal_from_pole_is_hip_depth_over_the_pole_scale(self, tmp_path, monkeypatch):
        df = pd.DataFrame({"frame_index": range(60), "depth_hip_m": 1.5})
        df.loc[:5, "depth_hip_m"] = 9.0  # outside the quiet window
        monkeypatch.setattr(
            cv, "get_pose", lambda *a, **k: cv.PoseOutput(df=df, source="y", runtime_s=1.0)
        )
        calib = _calibration(mpp=0.002)
        assert cv.focal_from_pole("r.mp4", calib, tmp_path) == pytest.approx(1.5 / 0.002)
        monkeypatch.setattr(
            cv,
            "get_pose",
            lambda *a, **k: cv.PoseOutput(df=df[["frame_index"]], source="y", runtime_s=1.0),
        )
        with pytest.raises(ValueError, match="depth_hip_m"):
            cv.focal_from_pole("r.mp4", calib, tmp_path)

    def test_acquire_pose_hands_over_full_video_and_the_mediapipe_pose(self, tmp_path, monkeypatch):
        trial = cv.Trial(video=tmp_path / "full.mp4", stem="kid", mass_kg=30.0, fps=120.0)
        px = pd.DataFrame({"frame_index": [0], "nose_x": 1.0})
        calls = []

        def fake_get_pose(roi, backend, workdir, **kw):
            calls.append((backend, kw))
            if backend == "mediapipe":
                return cv.PoseOutput(df=px, source="mediapipe", runtime_s=1.0)
            return cv.PoseOutput(df=px, source=backend, runtime_s=2.0, units="m")

        monkeypatch.setattr(cv, "get_pose", fake_get_pose)
        out = cv.acquire_pose(
            trial,
            tmp_path / "roi.mp4",
            _calibration(),
            "yolo3d_mono",
            tmp_path,
            spot_xy=(1.0, 2.0),
            focal=cv.FocalSpec(focal_px=1314.0),
        )
        assert out.units == "m"
        assert [c[0] for c in calls] == ["mediapipe", "yolo3d_mono"]
        kw = calls[1][1]
        assert kw["focal"] == (1314.0, "--focal-px") and kw["full_video"] == trial.video
        assert kw["pose_csv_px"] is px
        with pytest.raises(ValueError, match="focal length"):
            cv.acquire_pose(
                trial, tmp_path / "roi.mp4", _calibration(), "yolo3d_mono", tmp_path, spot_xy=None
            )

    def test_refused_without_focal_cli_exit_1_and_no_output_folder(self, tmp_path, capsys):
        folder = tmp_path / "v"
        folder.mkdir()
        _calibration().save_toml(folder / cv.CALIB_TOML_NAME)
        assert cv.main(["run", "-i", str(folder), "--backend", "yolo3d_mono"]) == 1
        assert "--focal-from-pole" in capsys.readouterr().err
        assert not list(folder.glob("processed_cmj_video_*"))
        assert cv.main(["compare", "-i", str(folder), "--backends", "yolo3d_mono"]) == 1

    def test_cli_passes_the_focal_options(self, monkeypatch, tmp_path):
        seen = {}
        monkeypatch.setattr(cv, "run_batch", lambda folder, **kw: seen.update(kw) or Path("r.html"))
        toml = tmp_path / "i.toml"
        toml.write_text("fx = 1.0\n", encoding="utf-8")
        cv.main(["run", "-i", "d", "--backend", "yolo3d_mono", "--focal-px", "1314"])
        assert seen["focal"] == cv.FocalSpec(focal_px=1314.0)
        cv.main(["run", "-i", "d", "--intrinsics-toml", str(toml), "--focal-from-pole"])
        assert seen["focal"] == cv.FocalSpec(intrinsics_toml=toml, from_pole=True)
        cv.main(["run", "-i", "d"])
        assert seen["focal"] is None

    def test_gui_command_carries_the_focal_options(self, tmp_path):
        cmd = cv.build_cli_command(
            tmp_path,
            mode="run",
            backend="yolo3d_mono",
            focal_px=1314.0,
            intrinsics_toml=tmp_path / "i.toml",
            focal_from_pole=True,
        )
        args = cv._build_parser().parse_args(cmd[3:])
        assert args.focal_px == 1314.0 and args.intrinsics_toml == str(tmp_path / "i.toml")
        assert args.focal_from_pole is True and args.backend == "yolo3d_mono"

    def test_report_labels_the_height_as_a_monocular_estimate(self, tmp_path):
        row = {
            "athlete": "kidSalto",
            "height_com_takeoff_ref_m": 0.2,
            "height_foot_contact_method_m": 0.19,
            "gravity_check_g_measured_m_s2": 9.5,
            "height_qc_status": "plausible",
            "height_label": "monocular estimate",
            "focal_px": 1314.0,
            "focal_source": "pole (not independent)",
        }
        row.update(cv.report_fields(row))
        table = cv.format_trial_table([row])
        assert "height*" in table and "1314 px" in table
        assert "monocular estimate, focal from pole (not independent)" in table
        assert "not independent" in table
        page = tmp_path / "r.html"
        cv.write_run_report(page, [row], {"method": "yolo3d_mono", "contacts": "keypoints"})
        text = page.read_text(encoding="utf-8")
        assert "Height (monocular estimate, focal from pole (not independent))" in text
        assert "1314 px" in text
        assert "not independent" in text and "scaled by the pole" not in text
        plain = {**row, "height_label": "pole-calibrated"}
        assert "scaled by the pole" in cv.format_trial_table([plain])


class TestGuiMethods:
    def test_one_choice_per_backend_with_cost_and_hardware(self):
        names = [m[0] for m in cv.METHOD_CHOICES]
        assert names == list(cv.BACKENDS)
        for _name, title, desc, cost, hardware in cv.METHOD_CHOICES:
            assert title and desc and cost and hardware
        text = " ".join(" ".join(m) for m in cv.METHOD_CHOICES).lower()
        for word in ("recommended", "winner", "best", "default"):
            assert word not in text
        hw = {m[0]: m[4] for m in cv.METHOD_CHOICES}
        assert hw["mediapipe"] == "CPU" and all(
            v.startswith("GPU") for k, v in hw.items() if k != "mediapipe"
        )
        assert "no pole" in cv.METHOD_CHOICES[-1][1].lower()

    def test_cuda_status_reports_the_reason_and_is_cached(self, monkeypatch):
        import types

        fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
        monkeypatch.setitem(sys.modules, "torch", fake)
        monkeypatch.setattr(cv, "_CUDA_CACHE", [])
        ok, reason = cv.cuda_status()
        assert ok is False and "CUDA" in reason
        fake.cuda.is_available = lambda: True  # cached: the first answer stays
        assert cv.cuda_status() == (False, reason)
        monkeypatch.setattr(cv, "_CUDA_CACHE", [])
        assert cv.cuda_status() == (True, "")

    def test_no_compare_checkbox_in_the_options_window(self):
        source = Path(cv.__file__).read_text(encoding="utf-8")
        assert "Compare all backends" not in source


class TestGuiHelpers:
    def test_build_cli_command_mirrors_the_cli(self, tmp_path):
        cmd = cv.build_cli_command(
            tmp_path,
            mode="run",
            calib_path=tmp_path / "c.toml",
            backend="sapiens2",
            contacts="sam3",
            depth_check="report",
            default_mass_kg=30.0,
        )
        assert cmd[:3] == [sys.executable, "-m", "vaila.cmj_video"]
        args = cv._build_parser().parse_args(cmd[3:])
        assert (args.command, args.backend, args.contacts, args.depth_check) == (
            "run",
            "sapiens2",
            "sam3",
            "report",
        )
        assert args.calib == str(tmp_path / "c.toml") and args.default_mass == 30.0
        cmd = cv.build_cli_command(tmp_path, mode="compare")
        assert cv._build_parser().parse_args(cmd[3:]).command == "compare"

    def test_find_calibration_video(self, folder):
        assert cv.find_calibration_video(folder) is None
        _write_video(folder / "ana.mp4", 16, 12, 2)
        _write_video(folder / "calib_pole.mp4", 16, 12, 2)
        found = cv.find_calibration_video(folder)
        assert found is not None and found.name == "calib_pole.mp4"
        _write_video(folder / "named.mp4", 16, 12, 2)
        _write_sheet_csv(
            folder,
            [{"sample_id": "ana", "video_mp4": "ana.mp4", "video_calibracao_mp4": "named.mp4"}],
        )
        found = cv.find_calibration_video(folder)
        assert found is not None and found.name == "named.mp4"


# ----------------------------------------------------------------------------
# real data smoke test (read-only, optional)
# ----------------------------------------------------------------------------
REAL = Path(
    "/media/preto/Expansion/filipe/i9/saltoVertical/salto_vailacut_20261125_114115/"
    "cropped_resized_20261125_194652/test_new"
)


@pytest.mark.skipif(not REAL.is_dir(), reason="real data folder not available")
def test_real_folder_sheets_and_trials():
    calib = _calibration(638, 1072, floor=974.7, spot=325.3)
    calib.calibration_video = "calib_cmj_bastao_crop_687_3_637_1072_1x.mp4"
    trials = cv.discover_trials(REAL, calib)
    if not trials:
        pytest.skip("no jump videos in the real folder")
    assert all(t.athlete_key and t.athlete != t.stem for t in trials)
    assert all(t.fps == pytest.approx(119.88, abs=0.01) and t.fps_source == "sheet" for t in trials)
    assert all(t.mass_kg and 20 < t.mass_kg < 60 for t in trials)
    assert all(t.mass_source.startswith("sheet:") for t in trials)
