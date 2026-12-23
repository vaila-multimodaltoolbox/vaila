"""
Project: vailá
Script: test_sam3dinov3_targets.py
Update Date: 22 December 2026
Version: 0.4.19

Target mode of sam3dinov3 (choose one person + one ball). No GPU needed.
"""

import argparse
import csv
import json

import cv2
import numpy as np
import pytest

import vaila.sam3dinov3 as s3d
from vaila import sam3dinov3_targets as t
from vaila.sam3sapiens2 import load_sam_guidance


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(6):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()
    return path


@pytest.fixture
def preview(tmp_path, video):
    path = tmp_path / "targets_preview.json"
    payload = {
        "video": t.video_info(video),
        "frame": 0,
        "detections": {
            "person": [{"id": 1, "box": [10, 10, 50, 120]}, {"id": 2, "box": [200, 20, 240, 130]}],
            "ball": [{"id": 1, "box": [60, 100, 72, 112]}],
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _box(x, y=100.0, size=20.0):
    return [x, y, x + size, y + size]


def test_numbering_is_left_to_right_after_nms():
    dets = [
        {"box": [200, 0, 220, 20], "score": 0.9},
        {"box": [10, 0, 30, 20], "score": 0.8},
        {"box": [11, 0, 31, 20], "score": 0.3},  # duplicate of the previous one
    ]
    numbered = t.number_detections(dets, "P")
    assert [d["label"] for d in numbered] == ["P1", "P2"]
    assert numbered[0]["box"][0] == 10


def test_selection_by_id_and_manual_box(video, preview):
    sel = t.resolve_selection(video, preview, 2, 1)
    assert sel["person"] == {"id": 2, "box": [200.0, 20.0, 240.0, 130.0]}
    assert sel["ball"]["box"] == [60.0, 100.0, 72.0, 112.0]
    manual = t.resolve_selection(video, preview, 2, ball_box=[1, 2, 11, 12])
    assert manual["ball"]["box"] == [1.0, 2.0, 11.0, 12.0]
    assert t.selection_signature(sel) != t.selection_signature(manual)
    assert s3d._video_dir_name(video, sel) == "clip_P2_B1"
    assert s3d._video_dir_name(video, manual).startswith("clip_P2_B1_")


def test_selection_errors(video, preview, tmp_path):
    with pytest.raises(ValueError, match="not in the preview"):
        t.resolve_selection(video, preview, 9)
    with pytest.raises(ValueError, match="--person-id"):
        t.resolve_selection(video, preview, None, 1)
    other = json.loads(preview.read_text())
    other["video"]["n_frames"] = 999
    wrong = tmp_path / "other.json"
    wrong.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="another video"):
        t.resolve_selection(video, wrong, 1)
    other["video"] = {**t.video_info(video), "name": "another.mp4"}
    wrong.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="another video"):
        t.resolve_selection(video, wrong, 1)


def test_tracker_drift_is_replaced_and_unseen_frames_are_not_measured():
    n = 30
    truth = [_box(100 + 5 * i) for i in range(n)]
    tracker = list(truth)
    candidates = [[(b, 0.6)] for b in truth]
    for i in range(10, 22):
        tracker[i] = _box(100 + 5 * i, y=160.0)  # sits on the shoe
    candidates[10] = []  # ball hidden on the first drifted frame
    measured, status, predicted = t.repair_track(tracker, candidates, seed_frame=0)
    assert status[9] == "tracked"
    assert status[11:22] == ["reacquired"] * 11
    assert measured[15] == truth[15]
    assert measured[10] is None and status[10] == "predicted" and predicted[10] is not None


def test_a_second_ball_is_never_reacquired():
    """Regression: a half-hidden ball at the start was swapped for a static one."""
    n = 30
    truth = [_box(100) for _ in range(n)]
    other = _box(60, y=40.0)
    candidates = [[(b, 0.6), (other, 0.9)] for b in truth]
    for i in range(1, 7):
        candidates[i] = [(other, 0.9)]  # the target is not detected
    measured, status, _ = t.repair_track(list(truth), candidates, seed_frame=0)
    assert measured == truth
    assert status[1:7] == ["unverified"] * 6


def test_lost_without_candidates_stays_empty():
    tracker = [_box(100), None, None, _box(100)]
    measured, status, predicted = t.repair_track(tracker, [[], [], [], []], seed_frame=0)
    assert measured[1] is None and status[1] == "predicted" and predicted[1] is not None
    measured, status, predicted = t.repair_track([None] * 3, [[], [], []], seed_frame=0)
    assert status == ["lost"] * 3 and predicted == [None] * 3


def test_elongated_unconfirmed_box_is_not_a_ball():
    boxes = [_box(100), [100.0, 100.0, 160.0, 118.0], _box(100)]
    candidates = [[(_box(100), 0.6)], [], [(_box(100), 0.6)]]
    measured, status, _ = t.repair_track(boxes, candidates, 0, round_target=True)
    assert measured[1] is None and status[1] == "predicted"
    assert t.repair_track(boxes, candidates, 0)[1][1] == "unverified"  # person: kept


def test_pixel_csv_and_person_only_sam_dir(tmp_path, video):
    info = t.video_info(video)
    boxes = [_box(10)] * 5 + [None]
    t.write_sam_dir(tmp_path, info, 24, boxes, [[] for _ in boxes], [0.01] * 6)
    guidance = load_sam_guidance(tmp_path)
    assert {r["obj_id"] for rows in guidance.tracks_by_frame.values() for r in rows} == {24}
    assert len((tmp_path / "sam_frames_meta.csv").read_text().split()) == 7

    ball = {0: {"status": "tracked", "box": _box(50)}, 1: {"status": "predicted", "box": None}}
    t.write_pixel_csv(tmp_path / "px.csv", 2, {0: (1.0, 2.0)}, ball)
    with (tmp_path / "px.csv").open() as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["frame", "p1_x", "p1_y", "p2_x", "p2_y", "p3_x", "p3_y"]
    assert rows[1] == ["0", "1.00", "2.00", "60.00", "120.00", "60.00", "110.00"]
    assert rows[2] == ["1", "", "", "", "", "", ""]


def test_sam_run_of_other_targets_is_not_reused(tmp_path, video, preview):
    info = t.video_info(video)
    sam = tmp_path / "out" / "sam3"
    sam.mkdir(parents=True)
    t.write_sam_dir(sam, info, 1, [_box(10)] * 6, [[] for _ in range(6)], [1.0] * 6)
    one = t.resolve_selection(video, preview, 1)
    two = t.resolve_selection(video, preview, 2)
    (sam / t.SELECTION_FILE).write_text(json.dumps(one))
    assert s3d._reusable_local_sam(sam.parent, video, one) == sam.resolve()
    assert s3d._reusable_local_sam(sam.parent, video, two) is None
    assert s3d._reusable_local_sam(sam.parent, video, None) is None
    assert s3d._video_dir_name(video, two) == "clip_P2"
    assert s3d._video_dir_name(video, None) == "clip"


def test_target_flags_reach_workers_and_gui_cli(tmp_path, video, preview):
    args = s3d._build_parser().parse_args(
        ["-i", str(video), "-o", str(tmp_path), "--targets", str(preview)]
        + ["--person-id", "2", "--ball-box", "1", "2", "11", "12"]
    )
    cmd = s3d.build_worker_command(video, tmp_path, tmp_path / "w", args, sam_dir=None)
    again = s3d._build_parser().parse_args(cmd[3:])
    assert again.person_id == 2 and again.targets == preview
    assert again.ball_box == [1.0, 2.0, 11.0, 12.0]

    settings = s3d.Sam3dGuiSettings(
        video, tmp_path, None, None, "person", 0, 1, 0.1, 5, 1, "full", True, True, False,
        None, None, target_preview=preview, person_id=2, ball_id=1,
    )  # fmt: skip
    cli = s3d._format_gui_cli(settings)
    assert cli[cli.index("--person-id") + 1] == "2"
    assert cli[cli.index("--ball-id") + 1] == "1"


def test_no_target_flags_keeps_the_original_mode(tmp_path, video):
    args = argparse.Namespace(targets=None, person_id=None, ball_id=None)
    assert s3d._target_selection(args, video) is None


# --------------------------------------------------------------------------- #
# selection by initial region (batch)
# --------------------------------------------------------------------------- #
def _det(number, x1, y1, x2, y2):
    return {"id": number, "box": [x1, y1, x2, y2], "score": 0.9}


def _regions(tmp_path, ball=True):
    objects = {"person": [0.0, 0.0, 0.5, 1.0]}
    if ball:
        objects["ball"] = [0.0, 0.5, 0.5, 1.0]
    path = t.save_regions(tmp_path / "regions.toml", objects)
    return path, t.load_regions(path)


def test_regions_file_round_trip_and_validation(tmp_path):
    path, regions = _regions(tmp_path)
    assert regions["objects"] == {"person": [0.0, 0.0, 0.5, 1.0], "ball": [0.0, 0.5, 0.5, 1.0]}
    assert regions["step_seconds"] == 0.25
    assert t.regions_hash(regions) != t.regions_hash(_regions(tmp_path, ball=False)[1])
    box = [0.1, 0.1, 0.9, 0.9]
    t.save_regions(path, {"Traffic Cone": box, "Sports Ball": box, "person": box})
    assert list(t.load_regions(path)["objects"]) == ["person", "ball", "traffic cone"]
    path.write_text("[regions]\nperson = [10, 10, 200, 200]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fractions"):
        t.load_regions(path)
    path.write_text("[regions]\nball = [0, 0, 1, 1]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="person"):
        t.load_regions(path)


def test_region_picks_the_largest_and_most_central():
    region = [0.0, 0.0, 1.0, 1.0]
    small_central = _det(1, 480, 450, 520, 550)
    large_near = _det(2, 350, 300, 550, 700)
    large_edge = _det(3, 0, 0, 200, 400)
    picked, count = t.pick_in_region(
        [small_central, large_near, large_edge], region, 1000, 1000, "person"
    )
    assert picked is not None and picked["id"] == 2 and count == 3
    # Same size: the central one wins.
    picked, _ = t.pick_in_region(
        [_det(1, 0, 0, 100, 100), _det(2, 450, 450, 550, 550)], region, 1000, 1000, "ball"
    )
    assert picked is not None and picked["id"] == 2
    # A person is placed by the feet, not the box centre.
    assert t.pick_in_region([_det(1, 0, 0, 100, 900)], [0, 0, 1, 0.5], 1000, 1000, "person") == (
        None,
        0,
    )


def test_seed_frame_waits_for_both_targets_and_flags(tmp_path):
    _, regions = _regions(tmp_path)
    assert t.seed_frames(regions, 60.0, 1000)[:3] == [0, 15, 30]
    assert t.seed_frames(regions, 60.0, 1000)[-1] == 120
    person = _det(4, 100, 100, 200, 900)
    ball = _det(2, 150, 850, 180, 880)

    def _detect(frame):
        return {"person": [person] if frame >= 15 else [], "ball": [ball] if frame >= 30 else []}

    found = t.choose_seed(_detect, [0, 15, 30], regions, 1000, 1000)
    assert found["frame"] == 30 and found["chosen"] == {"person": 4, "ball": 2}
    assert found["flags"] == []
    no_ball = t.choose_seed(_detect, [0, 15], regions, 1000, 1000)
    assert no_ball["frame"] == 15 and no_ball["flags"] == ["no_ball"]
    nobody = t.choose_seed(_detect, [0], regions, 1000, 1000)
    assert "no_person" in nobody["flags"] and nobody["chosen"]["person"] is None
    _, person_only = _regions(tmp_path, ball=False)
    assert t.choose_seed(_detect, [15], person_only, 1000, 1000)["flags"] == []


def _make_video(path, frames=8):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(frames):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()


def test_region_batch_gives_each_video_its_own_targets(tmp_path, monkeypatch):
    folder = tmp_path / "videos"
    folder.mkdir()
    for name in ("a.mp4", "b.mp4", "nobody.mp4"):
        _make_video(folder / name)
    regions_path, regions = _regions(tmp_path)
    signature = t.regions_hash(regions)
    commands = []

    def _fake_select(videos, output_base, args):
        out = output_base / t.SELECTION_DIR
        for video in videos:
            number = None if video.stem == "nobody" else {"a": 1, "b": 3}[video.stem]
            (out / video.stem).mkdir(parents=True)
            data = {
                "video": t.video_info(video),
                "regions_hash": signature,
                "frame": 2 if video.stem == "b" else 0,
                "chosen": {"person": number, "ball": None},
                "detections": {
                    "person": [_det(number, 10, 10, 50, 200)] if number else [],
                    "ball": [],
                },
            }
            (out / video.stem / t.PREVIEW_JSON).write_text(json.dumps(data), encoding="utf-8")
        return out

    def _fake_worker(cmd, **_kwargs):
        commands.append(cmd)
        output_dir = s3d.Path(cmd[cmd.index("--worker-output-dir") + 1])
        output_dir.mkdir(parents=True, exist_ok=True)
        video = s3d.Path(cmd[cmd.index("-i") + 1])
        args = s3d._build_parser().parse_args(cmd[3:])
        selection = s3d._target_selection(args, video)
        summary = {"status": "complete", "targets": t.selection_signature(selection)}
        (output_dir / "sam3dinov3_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return argparse.Namespace(returncode=0)

    monkeypatch.setattr(s3d, "_select_by_regions", _fake_select)
    monkeypatch.setattr(s3d, "run_isolated_gpu_subprocess", _fake_worker)
    parser = s3d._build_parser()
    args = parser.parse_args(
        ["-i", str(folder), "-o", str(tmp_path / "out"), "--regions", str(regions_path)]
    )
    result = s3d._run_directory_batch(folder, tmp_path / "out", None, args, parser)
    assert result is not None
    succeeded, failed, base = result
    assert (succeeded, failed) == (2, 0)
    assert all("--regions" not in cmd for cmd in commands)
    assert [cmd[cmd.index("--person-id") + 1] for cmd in commands] == ["1", "3"]
    tag = signature[:6]
    assert (base / f"a_R{tag}").is_dir() and (base / f"b_R{tag}").is_dir()
    batch = json.loads((base / "sam3dinov3_batch_summary.json").read_text(encoding="utf-8"))
    assert batch["skipped"] == ["nobody.mp4: no_person"]


def test_regions_flag_rejects_ids(tmp_path, monkeypatch, capsys):
    regions_path, _ = _regions(tmp_path)
    base = [
        "sam3dinov3.py",
        "-i",
        str(tmp_path),
        "-o",
        str(tmp_path),
        "--regions",
        str(regions_path),
    ]
    monkeypatch.setattr("sys.argv", [*base, "--person-id", "1"])
    with pytest.raises(SystemExit):
        s3d.main()
    assert "cannot be combined" in capsys.readouterr().err
    monkeypatch.setattr(
        "sys.argv", ["sam3dinov3.py", "-i", str(tmp_path), "-o", str(tmp_path), "--select-only"]
    )
    with pytest.raises(SystemExit):
        s3d.main()
    assert "requires --regions" in capsys.readouterr().err
    monkeypatch.setattr("sys.argv", [*base, "--sam-frame", "30"])
    with pytest.raises(SystemExit):
        s3d.main()
    assert "--sam-frame" in capsys.readouterr().err
    row = t._report_row("v", {"chosen": {"person": 1, "ball": 2}, "flags": ["no_ball"]})
    assert row["status"] == "ok"


def test_object_in_the_person_region_is_judged_from_the_feet():
    shared = [0.0, 0.0, 1.0, 1.0]
    regions = {"objects": {"person": shared, "ball": shared, "cone": shared}}
    detections = {
        "person": [_det(5, 600, 200, 700, 900)],
        "ball": [_det(1, 485, 485, 515, 515), _det(2, 640, 870, 670, 900)],
        "cone": [],
    }
    found = t.choose_seed(lambda _f: detections, [0], regions, 1000, 1000)
    # Ball 1 is at the region centre, ball 2 at the athlete's feet.
    assert found["chosen"] == {"person": 5, "ball": 2, "cone": None}
    assert found["flags"] == ["no_cone", "ambiguous_ball"]
    row = t._report_row("v", {**found, "chosen": {"person": 5, "ball": 2, "cone": 3}})
    assert row["other_ids"] == "cone=3" and row["status"] == "ambiguous_ball"


def test_person_is_written_as_id_1_and_extra_objects_are_followed(tmp_path, video):
    boxes: list = [[10.0, 10.0, 50.0, 90.0]]
    info = t.video_info(video)
    preview = tmp_path / t.PREVIEW_JSON
    preview.write_text(
        json.dumps(
            {
                "video": info,
                "frame": 0,
                "detections": {
                    "person": [_det(24, 10, 10, 50, 90)],
                    "cone": [_det(3, 60, 60, 80, 90)],
                },
            }
        ),
        encoding="utf-8",
    )
    selection = t.resolve_selection(video, preview, 24, object_ids=["cone=3"])
    assert t.target_names(selection) == ["person", "cone"]
    assert s3d._video_dir_name(video, selection).endswith("_P24_cone3")
    assert '"output_id": 1' in (t.selection_signature(selection) or "")
    t.write_sam_dir(tmp_path, info, t.OUTPUT_PERSON_ID, boxes, [[]], [1.0])
    with (tmp_path / "sam_tracks.csv").open(encoding="utf-8") as fh:
        assert [row["obj_id"] for row in csv.DictReader(fh)] == ["1"]
    path = tmp_path / "pixel.csv"
    t.write_pixel_csv(path, 1, {0: (30, 90)}, {}, {"cone": {0: {"box": [60, 60, 80, 90]}}})
    with path.open(encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    assert row["p2_x"] == "" and float(row["p4_x"]) == 70 and float(row["p5_y"]) == 75
    args = s3d._build_parser().parse_args(
        ["-i", str(video), "--targets", str(preview), "--person-id", "24", "--object-id", "cone=3"]
    )
    cmd = s3d.build_worker_command(video, tmp_path, tmp_path, args, sam_dir=None)
    assert cmd[cmd.index("--object-id") + 1] == "cone=3"


def test_a_run_that_kept_the_preview_number_is_not_reused(tmp_path, video, preview):
    selection = t.resolve_selection(video, preview, 1)
    old = {k: v for k, v in selection.items() if k != "output_id"}
    (tmp_path / t.SELECTION_FILE).write_text(json.dumps(old), encoding="utf-8")
    assert t.saved_signature(tmp_path) != t.selection_signature(selection)
    (tmp_path / t.SELECTION_FILE).write_text(json.dumps(selection), encoding="utf-8")
    assert t.saved_signature(tmp_path) == t.selection_signature(selection)


def test_target_outputs_replace_files_of_an_earlier_run(tmp_path, video):
    sam_dir, out = tmp_path / "sam3", tmp_path / "out"
    sam_dir.mkdir()
    out.mkdir()
    selection = {"person": {"id": 24, "box": [1, 1, 9, 9]}, "ball": None}
    (sam_dir / t.SELECTION_FILE).write_text(json.dumps(selection), encoding="utf-8")
    t.write_target_tracks_csv(
        sam_dir / "v_person_tracks.csv", [[1, 1, 9, 9]], ["tracked"], [None], [1.0]
    )
    for name in ("v_id_24_markers.csv", "v_ball_tracks.csv", "v_id_01_markers.csv"):
        (out / name).write_text("x", encoding="utf-8")
    (out / "meshes").mkdir()
    np.savez(out / "meshes" / "frame_000000.npz", obj_ids=np.array([24]))
    np.savez(out / "meshes" / "frame_000001.npz", obj_ids=np.array([1]))
    timeline = {0: [{"person_id": 1, "keypoints_2d": [[5.0, 9.0]] * 3}]}
    meta, _files = s3d._write_target_outputs(
        out, "v", sam_dir, timeline, ["left_heel", "right_heel", "left_ankle"], 1
    )
    assert [p.name for p in (out / "meshes").iterdir()] == ["frame_000001.npz"]
    assert sorted(p.name for p in out.iterdir() if p.is_file()) == [
        "v_id_01_markers.csv",
        "v_person_tracks.csv",
        "v_targets_pixel.csv",
    ]
    assert meta["source_ids"] == {"person": 24}


def test_a_missing_object_keeps_its_pixel_columns(tmp_path, video):
    headers, legends = [], []
    for index, chosen in enumerate(({"chair": 1, "cone": 2}, {"chair": None, "cone": 2})):
        folder = tmp_path / str(index)
        sam_dir, out = folder / "sam3", folder / "out"
        sam_dir.mkdir(parents=True)
        out.mkdir()
        preview = folder / t.PREVIEW_JSON
        detections = {name: [_det(n, 10, 10, 50, 90)] for name, n in chosen.items() if n}
        detections["person"] = [_det(7, 10, 10, 50, 90)]
        data = {
            "video": t.video_info(video),
            "frame": 0,
            "detections": detections,
            "chosen": {"person": 7, **chosen},
        }
        preview.write_text(json.dumps(data), encoding="utf-8")
        ids = [f"{name}={n}" for name, n in chosen.items() if n]
        selection = t.resolve_selection(video, preview, 7, object_ids=ids)
        assert selection["requested"] == ["chair", "cone"]
        (sam_dir / t.SELECTION_FILE).write_text(json.dumps(selection), encoding="utf-8")
        timeline = {0: [{"person_id": 1, "keypoints_2d": [[5.0, 9.0]] * 3}]}
        meta, _ = s3d._write_target_outputs(
            out, "v", sam_dir, timeline, ["left_heel", "right_heel", "left_ankle"], 1
        )
        headers.append((out / "v_targets_pixel.csv").read_text().splitlines()[0])
        legends.append(meta["pixel_points"])
    assert headers[0] == headers[1] and headers[0].endswith("p7_x,p7_y")
    assert legends[0] == legends[1] and legends[1]["p6"] == "cone bottom"
