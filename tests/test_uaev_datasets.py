"""Loader tests with tiny on-the-fly fixtures (MOT, YOLO-txt, COCO-json) + API smoke tests."""

import json

import cv2
import numpy as np
import pytest

from uaev.datasets import coco_id, label_frame, load_coco, load_mot, load_yolo
from uaev.matching import FP, IGNORE, TP


def _img(path, w=200, h=100):
    cv2.imwrite(str(path), np.full((h, w, 3), 90, np.uint8))


def test_coco_id_aliases():
    assert coco_id("Pedestrian") == 0 and coco_id("motorbike") == 3 and coco_id("van") == 2
    assert coco_id("traffic-light") is None
    assert coco_id("large_truck") == 7


def test_load_mot_gt_and_ignore(tmp_path):
    seq = tmp_path / "MOT17-XX"
    (seq / "img1").mkdir(parents=True)
    (seq / "gt").mkdir()
    for i in (1, 2):
        _img(seq / "img1" / f"{i:06d}.jpg")
    # frame,id,x,y,w,h,flag,class,visibility
    (seq / "gt" / "gt.txt").write_text(
        "1,1,10,10,20,40,1,1,1.0\n"     # visible pedestrian -> GT
        "1,2,60,10,20,40,1,1,0.1\n"     # heavily occluded -> ignore
        "1,3,100,10,20,40,0,7,1.0\n"    # static person -> ignore
        "2,1,12,10,20,40,1,1,1.0\n")
    (s,) = load_mot(str(tmp_path))
    f1 = s.frames[0]
    assert len(s.frames) == 2 and s.classes == {0}
    np.testing.assert_allclose(f1.boxes, [[10, 10, 30, 50]])
    assert len(f1.ign_boxes) == 2


def test_load_yolo_groups_sequences_and_maps_classes(tmp_path):
    imgs, labs = tmp_path / "images", tmp_path / "labels"
    imgs.mkdir()
    labs.mkdir()
    for name in ("camA_000001", "camA_000002", "camB_000001"):
        _img(imgs / f"{name}.jpg")
    (labs / "camA_000001.txt").write_text("0 0.5 0.5 0.2 0.4\n2 0.1 0.1 0.1 0.1\n")
    (tmp_path / "classes.txt").write_text("car\nbus\ntraffic sign\n")
    seqs = {s.name: s for s in load_yolo(str(imgs), str(labs), str(tmp_path / "classes.txt"))}
    assert set(seqs) == {"camA", "camB"}
    f = seqs["camA"].frames[0]
    np.testing.assert_allclose(f.boxes, [[80, 30, 120, 70]], atol=1e-4)
    assert f.classes.tolist() == [2] and f.ign_classes.tolist() == [-1]  # sign -> agnostic ignore
    assert seqs["camA"].classes == {2, 5}


def test_load_coco_and_label_frame(tmp_path):
    _img(tmp_path / "a.jpg")
    ann = {"images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100}],
           "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "person"}],
           "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 30], "iscrowd": 0},
                           {"id": 2, "image_id": 1, "category_id": 2, "bbox": [100, 10, 30, 60], "iscrowd": 1}]}
    (tmp_path / "ann.json").write_text(json.dumps(ann))
    (s,) = load_coco(str(tmp_path), str(tmp_path / "ann.json"))
    f = s.frames[0]
    preds = np.array([[10, 10, 50, 40],      # matches car -> TP
                      [100, 10, 130, 70],    # crowd person region -> IGNORE
                      [150, 50, 190, 90],    # car where nothing is -> FP
                      [10, 10, 50, 40]])     # 'bench' (COCO 13): not annotated by dataset -> IGNORE
    labels = label_frame(f, preds, [2, 0, 2, 13], [0.9, 0.8, 0.7, 0.6], s.classes)
    assert labels.tolist() == [TP, IGNORE, FP, IGNORE]


# ---------------------------------------------------------------- API (no model needed)

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from uaev.api import app
    return TestClient(app)


def test_api_corruptions_and_results(client):
    r = client.get("/api/corruptions").json()
    assert "clean" in r["corruptions"] and r["severities"] == [1, 2, 3, 4, 5]
    res = client.get("/api/results")
    assert res.status_code in (200, 404)
    if res.status_code == 200:
        assert "operating_points" in res.json() and "per_condition" in res.json()


def test_api_blocks_path_traversal(client):
    assert client.get("/api/stream", params={"video": "../README.md"}).status_code == 404
    assert client.get("/api/videos/thumbnail", params={"video": "../../etc/passwd"}).status_code == 404


def test_api_rejects_bad_upload(client):
    r = client.post("/api/videos", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_load_coco_drops_placeholder_boxes(tmp_path):
    _img(tmp_path / "a.jpg")
    ann = {"images": [{"id": 1, "file_name": "a.jpg"}], "categories": [{"id": 3, "name": "car"}],
           "annotations": [{"id": 1, "image_id": 1, "category_id": 3, "bbox": [1000, 1000, -1000, -1000]},
                           {"id": 2, "image_id": 1, "category_id": 3, "bbox": [10, 10, 40, 30]}]}
    (tmp_path / "ann.json").write_text(json.dumps(ann))
    (s,) = load_coco(str(tmp_path), str(tmp_path / "ann.json"))
    assert len(s.frames[0].boxes) == 1


def test_roi_mask_marks_outside_detections_ignore(tmp_path):
    from uaev.datasets import FrameGT, Sequence
    from uaev.real_eval import _rows
    from uaev.detector import Detection

    fr = FrameGT("x", np.array([[10, 10, 50, 50]], np.float32), np.array([2]),
                 np.zeros((0, 4), np.float32), np.zeros(0, int))
    seq = Sequence("s", [fr], {2})
    dets = [Detection(np.array([10, 10, 50, 50], np.float32), 0.9, 2, "car"),
            Detection(np.array([150, 60, 190, 90], np.float32), 0.8, 2, "car")]  # parked car outside ROI
    boxes = np.array([d.bbox for d in dets])
    roi = np.zeros((100, 200), bool)
    roi[:, :100] = True
    out = (dets, boxes, np.array([2, 2]), np.array([0.9, 0.8]), np.array([0.9, 0.9]),
           [{"conf": 0.9}, {"conf": 0.8}])
    rows = _rows(seq, 0, fr, 1.0, out, np.zeros((100, 200, 3), np.uint8), roi=roi)
    assert [r["label"] for r in rows] == [TP, IGNORE]


def test_fp_types():
    from uaev.real_eval import fp_types

    gt = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], np.float32)
    gt_cls = np.array([2, 2])
    boxes = np.array([[0, 0, 10, 10],      # TP
                      [0, 0, 10, 10],      # duplicate
                      [50, 50, 60, 60],    # same place, wrong class
                      [52, 52, 66, 66],    # poorly placed box on a real object
                      [100, 100, 120, 120]], np.float32)  # nothing there
    labels = np.array([1, 0, 0, 0, 0])
    assert fp_types(labels, boxes, np.array([2, 2, 7, 2, 2]), gt, gt_cls) == [
        "", "duplicate", "wrong_class", "poor_box", "background"]


def _study_tables(seed=0):
    import pandas as pd
    from uaev.features import FEATURE_SETS

    rng = np.random.default_rng(seed)
    feats = sorted({f for fs in FEATURE_SETS.values() for f in fs})
    rows = []
    for site in ["A", "B", "C"]:
        for clip in (1, 2):
            for frame in range(0, 50, 5):
                for _ in range(6):
                    real = rng.random() < 0.6
                    r = {f: rng.normal() for f in feats}
                    r.update(conf=float(np.clip((0.6 if real else 0.35) + rng.normal(0, 0.15), 0.1, 1)),
                             trk_hit_rate=float(np.clip((0.9 if real else 0.4) + rng.normal(0, 0.1), 0, 1)),
                             label=int(real), sequence=f"{site}-{clip}", frame=frame, trust=rng.random(),
                             fp_type="" if real else rng.choice(["background", "poor_box"]))
                    rows.append(r)
    aau = pd.DataFrame(rows)
    aau["site"] = aau["sequence"].str.rsplit("-", n=1).str[0]
    seq = aau.groupby("sequence").agg(frames=("frame", "nunique"), gt=("label", "sum")).reset_index()
    seq["site"] = seq["sequence"].str.rsplit("-", n=1).str[0]
    virat = aau.drop(columns=["sequence", "site", "frame", "fp_type", "trust"]).copy()
    return aau, seq, virat


def test_real_study_experiments_run():
    from uaev.real_study import e1_error_anatomy, e3_transfer, loio

    aau, seq, virat = _study_tables()
    e3 = e3_transfer(virat, aau, seq, ["physics_lr"])
    assert "physics_lr:invariant" in e3["gates"]
    r4 = loio(aau, seq, ["physics_lr"])
    assert r4["methods"]["conf"]["recall"] > 0 and r4["best_gate"].startswith("physics_lr:")
    r6 = loio(aau, seq, ["physics_lr"], calib_frac=0.2)
    assert r6["n_test_frames"] < r4["n_test_frames"]
    r5 = loio(aau, seq, ["physics_lr"], virat=virat)
    assert set(r5["methods"]) == set(r4["methods"])
    e1 = e1_error_anatomy(aau, {"t": ("trust", 0.5)})
    assert set(e1["by_type"]) <= {"background", "poor_box"}


def test_api_gates_and_auto_resolution(client):
    from uaev.api import _resolve_gate

    ids = {g["id"] for g in client.get("/api/gates").json()["gates"]}
    assert "synthetic" in ids
    assert _resolve_gate("auto", "rain") == "synthetic"
    if "real" in ids:
        assert _resolve_gate("auto", "clean") == "real"
    assert client.get("/api/stream", params={"video": "x.mp4", "gate": "nope"}).status_code in (400, 404)


def test_merged_labels_forgive_vehicle_subclass():
    from uaev.datasets import FrameGT, Sequence
    from uaev.detector import Detection
    from uaev.real_eval import _rows

    fr = FrameGT("x", np.array([[10, 10, 50, 50]], np.float32), np.array([2]),
                 np.zeros((0, 4), np.float32), np.zeros(0, int))
    seq = Sequence("s", [fr], {2, 7})
    dets = [Detection(np.array([10, 10, 50, 50], np.float32), 0.9, 7, "truck")]  # car labelled as truck
    out = (dets, np.array([d.bbox for d in dets]), np.array([7]), np.array([0.9]), np.array([0.9]), [{"conf": 0.9}])
    (row,) = _rows(seq, 0, fr, 1.0, out, np.zeros((100, 100, 3), np.uint8))
    assert row["label"] == FP and row["label_merged"] == TP and row["fp_type"] == "wrong_class"


def test_paper_study_end_to_end(tmp_path):
    from uaev.paper_study import main as paper_main

    for ds, det, seed in [("aau", "yolo11n.pt", 0), ("mot17", "yolo11n.pt", 1)]:
        aau, seq, _ = _study_tables(seed)
        aau["cls"] = np.where(np.arange(len(aau)) % 3 == 0, 7, 2)
        aau["label_merged"] = aau["label"]
        aau["trk_age"] = np.clip(aau["trk_age"].abs() / 3, 0, 1)
        aau["trk_hit_rate"] = np.clip(aau["trk_hit_rate"], 0, 1)
        if ds == "mot17":
            aau["sequence"] = "MOT17-" + aau["sequence"]
            seq["sequence"] = "MOT17-" + seq["sequence"]
        meta = {"setup": {"tags": {"dataset": ds}, "detector": det}, "per_sequence": seq.to_dict("records")}
        (tmp_path / f"{ds}_x.json").write_text(json.dumps(meta))
        aau.to_csv(tmp_path / f"{ds}_x_detections.csv.gz", index=False)
    paper_main(["--runs", str(tmp_path), "--out", str(tmp_path)])
    R = json.loads((tmp_path / "paper_study.json").read_text())
    assert set(R["runs"]) == {"aau_x", "mot17_x"}
    assert "merged" in R["runs"]["aau_x"]["logo"] and "ours" in R["runs"]["mot17_x"]["logo"]["strict"]
    assert len(R["transfer"]) == 2
    assert (tmp_path / "PAPER_RESULTS.md").exists() and (tmp_path / "fig_logo_fp_change.png").exists()
