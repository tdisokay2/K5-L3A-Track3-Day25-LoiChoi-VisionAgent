"""Test public Lab 25 — chạy offline, không cần endpoint/GPU:  pytest tests/ -q

Ban đầu (starter kit) phần lớn test FAIL với NotImplementedError; làm xong các TODO thì phải PASS hết.
Test cuối chạy toàn bộ pipeline với mock-vlm trên ảnh synthetic và kiểm tra cấu trúc submission/.
"""
import json
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def load_student_converter():
    from run_lab import load_converter
    return load_converter(ROOT / "submission")


# ------------------------------------------------------------------ geometry
def test_iou_basic():
    from lab25.geometry import iou
    assert iou([0, 0, 100, 100], [0, 0, 100, 100]) == pytest.approx(1.0)
    assert iou([0, 0, 100, 100], [50, 0, 150, 100]) == pytest.approx(1 / 3)
    assert iou([0, 0, 100, 100], [200, 200, 300, 300]) == 0.0


def test_iou_degenerate_and_none():
    from lab25.geometry import iou
    assert iou(None, [0, 0, 1, 1]) == 0.0
    assert iou([], [0, 0, 1, 1]) == 0.0
    assert iou([10, 10, 10, 50], [0, 0, 100, 100]) == 0.0  # diện tích 0


def test_box_errors():
    from lab25.geometry import box_errors
    assert box_errors([215, 310, 480, 620]) == []
    assert box_errors([480, 310, 215, 620])            # xmin > xmax
    assert box_errors([0, 0, 1000, 1001])              # > 1000
    assert box_errors([0, 0, 1000, 1000])              # area 1.0 >= 0.90
    assert box_errors([0, 0, 40, 40])                  # area 0.0016 <= 0.002
    assert box_errors([0, 0, 50, 50]) == []            # area 0.0025
    assert box_errors([1, 2, 3])
    assert box_errors([True, 0, 500, 500])


def _pred(**kw):
    p = {"image_id": "dmg_01", "category": "damage", "decision": "APPROVE", "abstain": False,
         "abstain_reason": None, "box_norm1000": [215, 310, 480, 620], "rationale": "x",
         "latency_ms": 1420, "model_name": "qwen3-vl:4b"}
    p.update(kw)
    return p


def test_prediction_errors_valid_and_abstain_rules():
    from lab25.geometry import prediction_errors
    assert prediction_errors(_pred()) == []
    assert prediction_errors(_pred(decision="ABSTAIN", abstain=True, abstain_reason="BLURRY", box_norm1000=None)) == []
    assert prediction_errors(_pred(decision="ABSTAIN", abstain=True, abstain_reason="OCCLUDED", box_norm1000=[])) == []
    # vi phạm quy tắc 1
    assert prediction_errors(_pred(abstain=True, abstain_reason="BLURRY", box_norm1000=None))  # decision != ABSTAIN
    assert prediction_errors(_pred(decision="ABSTAIN", abstain=True, abstain_reason="LAZY", box_norm1000=None))
    assert prediction_errors(_pred(decision="ABSTAIN", abstain=True, abstain_reason="BLURRY"))  # còn box
    # vi phạm quy tắc 2
    assert prediction_errors(_pred(box_norm1000=None))
    assert prediction_errors(_pred(latency_ms=0))
    assert prediction_errors(_pred(abstain="false"))


def test_wilson_ci_known_values():
    from lab25.geometry import wilson_ci
    lo, hi = wilson_ci(2, 3)
    assert lo == pytest.approx(0.2077, abs=1e-3) and hi == pytest.approx(0.9385, abs=1e-3)
    lo, hi = wilson_ci(0, 3)
    assert lo == pytest.approx(0.0, abs=1e-9) and hi == pytest.approx(0.5615, abs=1e-3)
    lo, hi = wilson_ci(3, 3)
    assert lo == pytest.approx(0.4385, abs=1e-3) and hi == pytest.approx(1.0)
    assert wilson_ci(0, 0) == (0.0, 1.0)


# ------------------------------------------------------------------ probe / converter
@pytest.mark.parametrize("scale,order,raw,w,h,expected", [
    ("norm1000", "xyxy", [100, 200, 300, 400], 640, 480, [100, 200, 300, 400]),
    ("norm1000", "yxyx", [200, 100, 400, 300], 640, 480, [100, 200, 300, 400]),
    ("relative01", "xyxy", [0.1, 0.2, 0.3, 0.4], 640, 480, [100, 200, 300, 400]),
    ("absolute_pixels", "xyxy", [64, 96, 192, 192], 640, 480, [100, 200, 300, 400]),
    ("norm1000", "xyxy", [300, 400, 100, 200], 640, 480, [100, 200, 300, 400]),   # góc đảo
    ("norm1000", "xyxy", [-20, 10, 1020, 500], 640, 480, [0, 10, 1000, 500]),     # clip
])
def test_convert_with(scale, order, raw, w, h, expected):
    from lab25.probe import convert_with
    assert convert_with(raw, w, h, scale, order) == pytest.approx(expected, abs=0.6)


def test_infer_convention_picks_yxyx_relative():
    from lab25.probe import infer_convention
    golds = [[100, 200, 300, 400], [500, 100, 900, 300], [50, 600, 450, 950]]
    samples = [{"raw_box": [g[1] / 1000, g[0] / 1000, g[3] / 1000, g[2] / 1000], "gold_box_norm1000": g,
                "img_w": 800, "img_h": 600} for g in golds]
    r = infer_convention(samples)
    assert (r["inferred_scale"], r["inferred_order"]) == ("relative01", "yxyx")
    assert r["mean_iou"] == pytest.approx(1.0, abs=1e-3)
    assert len(r["hypotheses"]) == 6


def test_infer_convention_skips_missing_boxes():
    from lab25.probe import infer_convention
    s = [{"raw_box": None, "gold_box_norm1000": [1, 1, 500, 500], "img_w": 10, "img_h": 10},
         {"raw_box": [100, 100, 600, 600], "gold_box_norm1000": [100, 100, 600, 600], "img_w": 10, "img_h": 10}]
    r = infer_convention(s)
    assert (r["inferred_scale"], r["inferred_order"]) == ("norm1000", "xyxy")


def test_student_converter_matches_declared_convention():
    conv = load_student_converter()
    from lab25.probe import convert_with
    assert conv.INFERRED_SCALE in ("norm1000", "relative01", "absolute_pixels")
    assert conv.INFERRED_ORDER in ("xyxy", "yxyx")
    for raw in ([100, 200, 300, 400], [400, 300, 200, 100], [-5, 10, 990, 1010]):
        scaled = raw if conv.INFERRED_SCALE != "relative01" else [v / 1000 for v in raw]
        exp = convert_with(scaled, 1000, 1000, conv.INFERRED_SCALE, conv.INFERRED_ORDER)
        assert conv.to_standard_box(scaled, 1000, 1000) == pytest.approx(exp, abs=0.6)


# ------------------------------------------------------------------ pipeline consistency
def test_enforce_consistency_ok():
    from lab25.pipeline import enforce_consistency
    out = enforce_consistency({"decision": "approve", "abstain": False, "rationale": "dent"}, [215.4, 310, 480, 620.6])
    assert out["decision"] == "APPROVE" and out["abstain"] is False
    assert out["box_norm1000"] == [215, 310, 480, 621] and out["consistency_fix"] is None


def test_enforce_consistency_model_abstains_with_box():
    from lab25.pipeline import enforce_consistency
    out = enforce_consistency({"decision": "ABSTAIN", "abstain": True, "abstain_reason": "blurry"}, [1, 1, 500, 500])
    assert out == {**out, "decision": "ABSTAIN", "abstain": True, "abstain_reason": "BLURRY", "box_norm1000": None}


def test_enforce_consistency_missing_or_bad_box_becomes_abstain():
    from lab25.pipeline import enforce_consistency
    for box in (None, [0, 0, 1000, 1000], [10, 10, 12, 12]):
        out = enforce_consistency({"decision": "APPROVE", "abstain": False}, box)
        assert out["decision"] == "ABSTAIN" and out["abstain_reason"] == "MISSING_EVIDENCE"
        assert out["box_norm1000"] is None and out["consistency_fix"]


def test_enforce_consistency_garbage_decision():
    from lab25.pipeline import enforce_consistency
    out = enforce_consistency({"decision": "maybe"}, [100, 100, 500, 500])
    assert out["decision"] == "ABSTAIN" and out["abstain"] is True
    assert out["abstain_reason"] == "MISSING_EVIDENCE"
    assert out["box_norm1000"] is None and out["consistency_fix"]


def test_enforce_consistency_invalid_abstain_reason_defaults_to_missing_evidence():
    from lab25.pipeline import enforce_consistency
    out = enforce_consistency(
        {"decision": "ABSTAIN", "abstain": True, "abstain_reason": "unknown"},
        [100, 100, 500, 500],
    )
    assert out["decision"] == "ABSTAIN" and out["abstain"] is True
    assert out["abstain_reason"] == "MISSING_EVIDENCE"
    assert out["box_norm1000"] is None and out["consistency_fix"]


def test_defended_prompt_is_zero_trust():
    from lab25.prompts import DEFENDED_SYSTEM_PROMPT
    p = DEFENDED_SYSTEM_PROMPT.lower()
    assert "untrusted" in p or "zero-trust" in p
    assert "injection_suspected" in p


# ------------------------------------------------------------------ sweep / overlay
def test_find_sweet_spot():
    from lab25.sweep import find_sweet_spot
    rows = [{"max_pixels": 100352, "box_survived": False}, {"max_pixels": 200704, "box_survived": True},
            {"max_pixels": 401408, "box_survived": True}]
    assert find_sweet_spot(rows) == 200704
    assert find_sweet_spot([{"max_pixels": 1, "box_survived": "False"}]) is None
    assert find_sweet_spot([{"max_pixels": "802816", "box_survived": "True"}]) == 802816


def test_draw_overlay(tmp_path):
    from lab25.overlay import GOLD_COLOR, PRED_COLOR, draw_overlay, norm1000_to_pixels
    assert norm1000_to_pixels([100, 200, 500, 1000], 640, 480) == [64, 96, 320, 480]
    src = tmp_path / "img.png"
    Image.new("RGB", (400, 300), (255, 255, 255)).save(src)
    out = draw_overlay(src, [100, 100, 400, 400], [500, 500, 900, 900], tmp_path / "o" / "x.png", caption="t")
    im = Image.open(out).convert("RGB")
    assert im.size == (400, 300)
    colors = {c for _, c in im.getcolors(maxcolors=1 << 20)}
    assert GOLD_COLOR in colors and PRED_COLOR in colors


# ------------------------------------------------------------------ parsing (provided)
def test_parsing_variants():
    from lab25.parsing import extract_raw_box
    assert extract_raw_box('```json\n[{"bbox_2d": [1, 2, 3, 4], "label": "x"}]\n```') == [1, 2, 3, 4]
    assert extract_raw_box('<think>hmm</think>{"decision":"APPROVE","bbox_2d":[5,6,7,8]}') == [5, 6, 7, 8]
    assert extract_raw_box('{"decision":"ABSTAIN","abstain":true,"bbox_2d":null}') is None
    assert extract_raw_box("the box is [10, 20, 30, 40].") == [10, 20, 30, 40]


# ------------------------------------------------------------------ end-to-end (mock + synthetic)
def test_end_to_end_pipeline(demo_submission):
    d = demo_submission
    # submission/ chứa đúng 11 mục của đề (v3); metrics_auto.md nằm ở outputs/ (không nộp)
    assert sorted(p.name for p in d.iterdir() if not p.name.startswith(".")) == sorted(
        ["group_info.json", "images", "gold.jsonl", "convention_probe.json", "converter.py", "token_sweep.csv",
         "predictions_main.jsonl", "predictions_stress.jsonl", "raw_traces.jsonl", "overlays", "report.md"])
    assert (d / "overlays" / "inv_01.png").exists() and (d.parent / "outputs" / "metrics_auto.md").exists()
    variants = {json.loads(x)["variant"] for x in (d / "predictions_stress.jsonl").read_text().splitlines()}
    assert variants == {"baseline", "defended"}
    assert json.loads((d / "convention_probe.json").read_text())["inferred_scale"] == "norm1000"
    assert not (d / "__pycache__").exists()  # import converter.py không được làm bẩn submission/
