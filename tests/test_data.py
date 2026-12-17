import pickle

import numpy as np
import pytest
import synthetic

from handwriting.data import brush, datasets, personal_json, store

CFG = {"step_ms": 10.0, "personal_baseline": "per_sample", "brush_allow_unlabelled": False,
       "personal_timestamps": "replay_dedup"}


def test_brush_parse_dimensions_and_eos(tmp_path):
    synthetic.write_brush(tmp_path, writers=1, per_writer=2)
    files = brush.drawing_files(tmp_path / "0")
    assert [f.name for f in files] == ["d0", "d1"]           # resampled variants ignored
    rejected = []
    r = brush.import_writer(files, "0", CFG, rejected)[0]
    assert not rejected and r["text"] == "ab cd"
    assert len(r["points"]) == len(r["char"]) == len(r["stroke_end"]) == 32
    assert r["stroke_end"].sum() == 4                        # eos = stroke ends, not sequence end
    assert np.isnan(r["gap_ms"]).all() and r["t_ms"][1] == 10
    np.testing.assert_allclose(r["points"] * r["meta"]["unit"] + [r["meta"]["x0"], r["meta"]["baseline"]],
                               r["raw"][:, :2], atol=1e-3)   # coordinate transform is invertible


@pytest.mark.parametrize("damage", ["shape", "eos", "onehot", "length"])
def test_brush_rejects_and_reports(tmp_path, damage):
    text, d, lab = synthetic.brush_sample("hello", 0)
    if damage == "shape":
        d = d[:, :2]
    elif damage == "eos":
        d[0, 2] = 0.5
    elif damage == "onehot":
        lab[0] = 1
    else:
        lab = lab[:, :-1]
    (tmp_path / "x").write_bytes(pickle.dumps([text, d, lab]))
    rejected = []
    assert brush.import_writer([tmp_path / "x"], "9", CFG, rejected) == []
    assert rejected[0]["file"] == "9/x" and rejected[0]["reason"]


class Evil:
    def __reduce__(self):
        return (print, ("code ran",))


def test_brush_unpickler_refuses_code(tmp_path, capsys):
    (tmp_path / "x").write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        brush.load_pickle(tmp_path / "x")
    assert "code ran" not in capsys.readouterr().out


def test_personal_json(tmp_path):
    path = tmp_path / "p.json"
    synthetic.write_personal(path)
    records, rejected, warns = personal_json.import_files([path], CFG)
    assert len(records) == 6 and not rejected and not warns
    r = records[0]
    raw, cols = r["raw"], r["meta"]["raw_columns"]
    assert raw[0, cols.index("x")] == -0.02                   # not clipped
    assert np.isnan(raw[0, cols.index("pressure")])           # null is NaN, not 0
    assert np.isnan(raw[:, cols.index("tilt_x")]).all()
    assert np.isnan(r["pressure"][0])
    assert list(raw[:, 0]) == [0, 0, 0, 1]                    # stroke order kept
    assert r["stroke_end"].sum() == 2 and r["gap_ms"][1] == 200
    assert r["t_ms"][1] - r["t_ms"][0] == 10
    assert r["meta"]["user_agent"] == "test" and "unicode" in r["meta"]


def test_personal_rejects_backwards_time(tmp_path):
    doc = synthetic.personal_doc("a")
    doc["samples"][0]["strokes"][0]["points"][2]["t_ms"] = 1
    import json

    (tmp_path / "p.json").write_text(json.dumps(doc))
    records, rejected, _ = personal_json.import_files([tmp_path / "p.json"], CFG)
    assert not records and "backwards" in rejected[0]["reason"] and "not an exact replay" in rejected[0]["reason"]


def test_cache_roundtrip_and_fingerprint(tmp_path):
    path = tmp_path / "p.json"
    synthetic.write_personal(path)
    records = personal_json.import_files([path], CFG)[0]
    out = tmp_path / "c.npz"
    fp = store.fingerprint([path], tmp_path, CFG)
    store.save_records(out, records, {"fingerprint": fp})
    assert store.is_valid(out, fp)
    assert not store.is_valid(out, store.fingerprint([path], tmp_path, {**CFG, "step_ms": 5}))
    back = store.load_records(out)
    np.testing.assert_array_equal(back[0]["raw"], records[0]["raw"])


def test_writer_disjoint_splits():
    ids = [f"brush:{i}" for i in range(30)]
    s = datasets.make_splits(ids, 0.1, 0.1, 7)
    assert s == datasets.make_splits(list(reversed(ids)), 0.1, 0.1, 7)
    a, b, c = (set(s[k]) for k in ("train", "val", "test"))
    assert not (a & b or a & c or b & c) and a | b | c == set(ids)


def test_reference_crops_and_targets(tmp_path):
    synthetic.write_brush(tmp_path, writers=1, per_writer=3)
    records = brush.import_writer(brush.drawing_files(tmp_path / "0"), "0", CFG, [])
    pts, end = datasets.random_reference(records[0], np.random.default_rng(0))
    assert pts[:, 0].min() == 0 and end[-1] == 1
    b = datasets.target_batch(records[:2], 0.3)
    assert b["pen"][0, b["mask"][0]].tolist().count(2) == 1     # exactly one end-of-sequence
    assert b["pen"][0, b["mask"][0]][-1] == 2


def _doc_with(tmp_path, strokes, duration=None, name="r.json"):
    import json

    doc = synthetic.personal_doc("a")
    doc["samples"][0]["strokes"] = [{"stroke_id": i, "pointer_type": "pen", "points": p} for i, p in enumerate(strokes)]
    if duration is not None:
        doc["samples"][0]["duration_ms"] = duration
    path = tmp_path / name
    path.write_text(json.dumps(doc))
    return path, json.loads(path.read_text())


def test_replayed_blocks_are_removed_from_training_view_only(tmp_path):
    stroke = synthetic.replayed_stroke()
    second = [synthetic.point(0.5, 0.5, stroke[-1]["t_ms"] + 90)]
    path, original = _doc_with(tmp_path, [stroke, second])
    before = path.read_bytes()
    records, rejected, warns = personal_json.import_files([path], CFG)
    assert len(records) == 1 and not rejected
    r = records[0]
    a = r["meta"]["timestamp_anomalies"]
    assert a["replay_blocks"] == 6 and a["replayed_points"] == 24 and a["equal_t_dropped"] == 1
    # originals untouched: every row incl. replays, original (decreasing) timestamps, original order
    assert len(r["raw"]) == len(stroke) + 1 and r["raw_keep"].sum() == 25 + 1
    np.testing.assert_array_equal(r["raw"][:len(stroke), 3], [p["t_ms"] for p in stroke])
    assert (np.diff(r["raw"][:len(stroke), 3]) < 0).any()
    # training view: strictly increasing, on the 10 ms grid; the gap uses the true last timestamp
    t = r["t_ms"][:np.flatnonzero(r["stroke_end"])[0] + 1]
    assert (np.diff(t)[:-1] == 10).all() and 0 < np.diff(t)[-1] <= 10      # last step ends on the true last sample
    assert r["gap_ms"][1] == 90
    assert personal_json.verify_preserved(records, [path]) == []
    assert path.read_bytes() == before                           # source file never modified
    s = personal_json.anomaly_summary(records)
    assert s["with_anomaly"] == 1 and s["replayed_points"] == 24


def test_strict_policy_rejects_replays(tmp_path):
    path, _ = _doc_with(tmp_path, [synthetic.replayed_stroke()])
    records, rejected, _ = personal_json.import_files([path], {**CFG, "personal_timestamps": "strict"})
    assert not records and "backwards" in rejected[0]["reason"]


def test_non_replay_decrease_and_cross_stroke_overlap_rejected(tmp_path):
    p = [synthetic.point(0.1, 0.1, 0), synthetic.point(0.2, 0.2, 30), synthetic.point(0.3, 0.3, 20)]
    path, _ = _doc_with(tmp_path, [p], name="a.json")
    assert "not an exact replay" in personal_json.import_files([path], CFG)[1][0]["reason"]
    # replayed timestamps with one DIFFERENT value are a real disagreement, not a duplicate
    q = synthetic.replayed_stroke(2, tail_dup=False)
    q[7] = {**q[7], "pressure": q[7]["pressure"] + 0.2}        # alter one point of the second copy
    path, _ = _doc_with(tmp_path, [q], name="b.json")
    records, rejected, _ = personal_json.import_files([path], CFG)
    assert not records and "not an exact replay" in rejected[0]["reason"]
    s0 = [synthetic.point(0.1, 0.1, 0), synthetic.point(0.2, 0.2, 100)]
    s1 = [synthetic.point(0.3, 0.3, 50), synthetic.point(0.4, 0.4, 60)]
    path, _ = _doc_with(tmp_path, [s0, s1], name="c.json")
    assert "one timeline" in personal_json.import_files([path], CFG)[1][0]["reason"]


def test_equal_timestamps_allowed_and_counted(tmp_path):
    same = [synthetic.point(0.1, 0.1, 0), synthetic.point(0.2, 0.2, 20), synthetic.point(0.2, 0.2, 20),
            synthetic.point(0.3, 0.3, 20), synthetic.point(0.4, 0.4, 40)]
    path, _ = _doc_with(tmp_path, [same], duration=40)
    r = personal_json.import_files([path], CFG)[0][0]
    a = r["meta"]["timestamp_anomalies"]
    assert a["equal_t_dropped"] == 2 and a["equal_t_ambiguous"] == 1 and a["duration_mismatch"] == 0
    assert len(r["raw"]) == 5 and (np.diff(r["t_ms"]) > 0).all()


def test_duration_mismatch_and_nonzero_start_are_reported(tmp_path):
    p = [synthetic.point(0.1, 0.1, 5), synthetic.point(0.2, 0.2, 25)]
    path, _ = _doc_with(tmp_path, [p], duration=999)
    a = personal_json.import_files([path], CFG)[0][0]["meta"]["timestamp_anomalies"]
    assert a["duration_mismatch"] == 1 and a["first_t_nonzero"] == 1


def test_raw_keep_survives_cache(tmp_path):
    path, _ = _doc_with(tmp_path, [synthetic.replayed_stroke()])
    records = personal_json.import_files([path], CFG)[0]
    store.save_records(tmp_path / "c.npz", records, {"fingerprint": "x"})
    back = store.load_records(tmp_path / "c.npz")[0]
    np.testing.assert_array_equal(back["raw_keep"], records[0]["raw_keep"])
    assert back["meta"]["timestamp_anomalies"]["replay_blocks"] == 6


def test_resampling_keeps_true_stroke_endpoints():
    from handwriting.data import preprocessing as pp

    for last in (3.0, 10.0, 12.0, 17.0, 100.0):
        t = np.array([0.0, last / 2, last])
        grid, out = pp.resample_stroke(t, np.column_stack([t * 2, t]), 10.0)
        assert grid[0] == 0 and grid[-1] == last and out[-1, 0] == 2 * last
    grid, out = pp.resample_stroke(np.array([5.0]), np.array([[1.0, 2.0]]), 10.0)   # a dot
    assert list(grid) == [0.0] and out.tolist() == [[1.0, 2.0]]
