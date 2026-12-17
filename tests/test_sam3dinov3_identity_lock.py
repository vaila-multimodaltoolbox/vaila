"""Identity lock for sam3dinov3 (no GPU needed)."""

from pathlib import Path

from vaila.sam3dinov3 import _lock_identities
from vaila.sam3sapiens2 import SamGuidance


def _row(oid, x, score=0.9, w=100, h=200):
    return {
        "obj_id": oid,
        "x_px": x,
        "y_px": 50,
        "w_px": w,
        "h_px": h,
        "score": score,
        "area_px": w * h,
    }


def _g(frames):
    return SamGuidance(
        sam_dir=Path("."),
        tracks_by_frame=frames,
        contours_by_frame={},
        width=1000,
        height=1000,
        fps=30.0,
        n_frames=len(frames),
        contour_path=None,
    )


def _ids(out, f):
    return [int(r["obj_id"]) for r, _ in out.get(f, [])]


KW = {"min_score": 0.1, "min_area": 10, "max_persons": 1}


def test_stays_on_first_person():
    frames = {
        0: [_row(1, 100), _row(2, 600, score=0.5)],
        1: [_row(1, 100, score=0.4), _row(2, 600, score=0.99)],
        2: [_row(1, 100), _row(2, 600)],
    }
    out = _lock_identities(_g(frames), **KW)
    assert [_ids(out, f) for f in range(3)] == [[1], [1], [1]]


def test_reassigned_id_is_bridged():
    frames = {0: [_row(1, 100), _row(2, 700)], 1: [_row(5, 110), _row(2, 700)], 2: [_row(5, 115)]}
    out = _lock_identities(_g(frames), **KW)
    assert [_ids(out, f) for f in range(3)] == [[1], [1], [1]]


def test_far_person_not_adopted():
    frames = {0: [_row(1, 100)], 1: [_row(2, 800)], 2: [_row(1, 100)]}
    out = _lock_identities(_g(frames), **KW)
    assert _ids(out, 1) == []
    assert _ids(out, 2) == [1]


def test_lock_id_and_determinism():
    frames = {0: [_row(1, 100, score=0.99), _row(2, 600)], 1: [_row(1, 100), _row(2, 600)]}
    out = _lock_identities(_g(frames), lock_ids=[2], **KW)
    assert _ids(out, 0) == [2] and _ids(out, 1) == [2]
    assert _lock_identities(_g(frames), **KW) == _lock_identities(_g(frames), **KW)
