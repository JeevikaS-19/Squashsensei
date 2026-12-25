import json

import cv2
import pytest

from squash_sensei.annotations.schema import HALPE26_JOINTS, new_annotation_file, validate_annotations
from squash_sensei.dataset import manifest as mf
from squash_sensei.ingestion.contact_sheet import evenly_spaced_indices
from squash_sensei.pipeline import ingest_video, make_clip_id

pytestmark = pytest.mark.usefixtures("have_ffmpeg")


def _ingest(video, tmp_path, **kw):
    return ingest_video(video, out_root=tmp_path / "out", manifest_dir=tmp_path / "manifest",
                        project_root=tmp_path, every=10, **kw)


def test_clip_id_is_filesystem_safe():
    assert make_clip_id("v1_clips/Recording 2026-12-24 140400.mp4") == "recording_2026-12-24_140400"


def test_report_for_constant_rate_clip(cfr_video, tmp_path):
    res = _ingest(cfr_video, tmp_path)
    r = res.report
    assert (r["video"]["width"], r["video"]["height"]) == (320, 240)
    assert r["timing"]["frame_count"] == 60
    assert r["timing"]["duration_s"] == pytest.approx(2.0, abs=0.01)
    assert r["timing"]["measured_mean_fps"] == pytest.approx(30.0, rel=1e-3)
    assert r["timing"]["is_constant_frame_rate"] is True
    assert r["timing"]["timestamp_source"] == "ffmpeg_pts"
    assert r["frame_counts"]["opencv_decoded"] == r["frame_counts"]["timeline"] == 60
    assert r["issue_counts"]["error"] == 0
    json.dumps(r)                                                 # serialisable
    out = res.out_dir
    for name in ("metadata_report.json", "metadata_report.md", "timestamps.csv", "frame_stats.csv",
                 "frames_index.csv", "contact_sheet.png", "contact_sheet.json"):
        assert (out / name).is_file(), name
    assert res.frames_written == 6


def test_report_flags_timing_gap(vfr_video, tmp_path):
    codes = {i["code"] for i in _ingest(vfr_video, tmp_path).report["issues"]}
    assert {"TIMING_GAPS", "VARIABLE_FRAME_RATE"} <= codes


def test_source_video_is_untouched(cfr_video, tmp_path):
    before = cfr_video.read_bytes()
    _ingest(cfr_video, tmp_path)
    assert cfr_video.read_bytes() == before


def test_evenly_spaced_indices():
    assert evenly_spaced_indices(0, 100, 5) == [0, 25, 50, 74, 99]
    assert evenly_spaced_indices(0, 3, 10) == [0, 1, 2]
    assert evenly_spaced_indices(5, 5, 4) == []


def test_contact_sheet_maps_tiles_to_original_frames(cfr_video, tmp_path):
    res = _ingest(cfr_video, tmp_path, sheet_tiles=8, sheet_columns=4, sheet_tile_width=160)
    meta = json.loads((res.out_dir / "contact_sheet.json").read_text())
    assert len(meta["tiles"]) == 8 and meta["scaling_is_display_only"] is True
    assert meta["display_scale"] == pytest.approx(0.5) and meta["source_size_px"] == [320, 240]
    assert meta["tiles"][0]["frame_index"] == 0 and meta["tiles"][-1]["frame_index"] == 59
    assert cv2.imread(str(res.out_dir / "contact_sheet.png")) is not None


def test_manifest_entry_valid_and_human_fields_survive_reingest(cfr_video, tmp_path):
    human = {"source": {"url": "https://example.org/v"}, "camera": {"position": "high_back"},
             "clip": {"type": "pro_match"}, "usage": {"permission_status": "research_only_no_redistribution"}}
    res = _ingest(cfr_video, tmp_path, human=human)
    e = mf.load_entry(res.manifest_path)
    assert mf.validate_entry(e) == []
    assert e["usage"]["may_redistribute_frames"] is False and e["split"] == "unassigned"
    assert e["review"]["needs_review"] == ["source.acquisition_method"]
    # re-run with no human args: previous entries must not be wiped
    res2 = _ingest(cfr_video, tmp_path)
    e2 = mf.load_entry(res2.manifest_path)
    assert e2["source"]["url"] == "https://example.org/v" and e2["camera"]["position"] == "high_back"


def test_manifest_validation_catches_problems(cfr_video, tmp_path):
    e = mf.load_entry(_ingest(cfr_video, tmp_path).manifest_path)
    e["camera"]["position"] = "ceiling"
    e["usage"]["may_redistribute_frames"] = True
    errs = mf.validate_entry(e)
    assert any("camera.position" in x for x in errs) and any("redistribute_frames" in x for x in errs)


def _ann():
    return new_annotation_file("c", 320, 240, "jv", "2026-12-24T00:00:00Z")


def test_annotation_valid_example_and_timeline_check():
    a = _ann()
    a["frames"].append({
        "frame_index": 3, "timestamp_s": 0.1,
        "players": [{"player_id": 1, "bbox_xyxy": [10, 10, 100, 200], "joints": {
            "right_wrist": {"x": 50.5, "y": 60.0, "status": "visible"},
            "right_heel": {"x": None, "y": None, "status": "missing"}}}],
        "ball": {"status": "visible", "x": 100.0, "y": 90.0, "bbox_xyxy": None, "motion_blur": True}})
    times = [i / 30 for i in range(10)]
    assert validate_annotations(a, times) == []
    a["frames"][0]["timestamp_s"] = 0.5
    assert any("does not match timeline" in e for e in validate_annotations(a, times))


def test_annotation_rejects_bad_labels():
    a = _ann()
    a["frames"] += [
        {"frame_index": 1, "timestamp_s": 0.0, "players": [{"player_id": 1, "joints": {
            "elbow": {"x": 1, "y": 1, "status": "visible"},                    # unknown joint
            "nose": {"x": 5, "y": 5, "status": "missing"},                     # missing must be null
            "left_eye": {"x": 0.5, "y": 0.5, "status": "occluded"}}}]},        # fine
        {"frame_index": 1, "timestamp_s": 0.0, "ball": {"status": "visible", "x": None, "y": None}},   # dup + no coords
        {"frame_index": 2, "timestamp_s": 0.0, "ball": {"status": "visible", "x": 9000, "y": 10}},     # out of frame
    ]
    errs = " | ".join(validate_annotations(a))
    for needle in ("unknown joint", "requires x and y to be null", "duplicate frame_index", "requires numeric", "far outside"):
        assert needle in errs


def test_annotation_requires_original_pixels():
    a = _ann()
    a["coordinate_system"]["resized"] = True
    assert any("original pixels" in e for e in validate_annotations(a))


def test_halpe26_has_26_unique_joints():
    assert len(HALPE26_JOINTS) == len(set(HALPE26_JOINTS)) == 26
