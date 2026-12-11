from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from adapters.c200_replay.evaluate_accuracy import evaluate_models_against_ground_truth
from adapters.c200_replay.labeling._io import validate_and_clamp_bbox
from adapters.c200_replay.labeling.apply_audit_patch import apply_audit_patch
from adapters.c200_replay.labeling.build_finetune_dataset import build_finetune_dataset, crop_boxes_to_tile
from adapters.c200_replay.labeling.commit_frame_label import _dedup_boxes, commit_frame_label
from adapters.c200_replay.labeling.merge_and_eval_all_gt import _is_val_frame, merge_and_finalize
from adapters.c200_replay.labeling.prepare_audit_kit import prepare_audit_kit
from adapters.c200_replay.labeling.prepare_frame_kit import ZOOM_REGIONS, _poly_in_rect, prepare_frame_kit
from adapters.c200_replay.labeling.train_yolo11_ft import _extract_metrics
from adapters.c200_replay.run_yolo_baseline import _extract_preds, _is_custom_two_class_model


class TestLabelingPipelineGuards(unittest.TestCase):
    def _make_mini_repo(self, root: Path) -> None:
        (root / "data/cleaned").mkdir(parents=True)
        (root / "data/pic_clean").mkdir(parents=True)
        img = np.full((720, 1280, 3), 240, dtype=np.uint8)
        f1 = root / "data/pic_clean/2026-10-29_08-05-43_001.jpg"
        cv2.imwrite(str(f1), img)

        roi_cfg = {
            "seats": {
                "LC2-E-013": {
                    "seat_id": "LC2-E-013",
                    "vision_coverage": "PARTIAL",
                    "person_only": True,
                    "depth_rank": 44,
                    "person_polys": [[[834, 48], [890, 48], [890, 84], [834, 84]]],
                    "desk_polys": [],
                    "head_poly": [[854, 65], [888, 64], [888, 81], [854, 82]],
                },
                "LC2-E-108": {
                    "seat_id": "LC2-E-108",
                    "vision_coverage": "FULL",
                    "person_only": False,
                    "depth_rank": 98,
                    "person_polys": [[[400, 435], [550, 435], [550, 645], [400, 645]]],
                    "desk_polys": [[[405, 450], [545, 450], [545, 510], [405, 510]]],
                },
            }
        }
        (root / "data/cleaned/c200_roi_config.json").write_text(json.dumps(roi_cfg), encoding="utf-8")
        manifest = {
            "frames": [
                {
                    "frame_index": 1,
                    "timestamp": "2026-10-29T08:05:43",
                    "clean_file": "data/pic_clean/2026-10-29_08-05-43_001.jpg",
                }
            ]
        }
        (root / "data/cleaned/c200_frames_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        vis = {
            "model_name": "yolo11x",
            "frames": [
                {
                    "frame_index": 1,
                    "timestamp": "2026-10-29T08:05:43",
                    "clean_file": "data/pic_clean/2026-10-29_08-05-43_001.jpg",
                    "detections": [
                        {"category": "person", "label": "person", "conf": 0.9, "bbox": [410.0, 440.0, 530.0, 620.0]},
                    ],
                    "seat_states": {
                        "LC2-E-013": {"vision_state": 0, "confidence": 1.0},
                        "LC2-E-108": {"vision_state": 1, "confidence": 0.9},
                    },
                }
            ],
        }
        (root / "data/cleaned/c200_vision_yolo11x.json").write_text(json.dumps(vis), encoding="utf-8")

    def test_bbox_validation_and_priority_dedup(self) -> None:
        with self.assertRaises(ValueError):
            validate_and_clamp_bbox([float("nan"), 10, 50, 50], 1280, 720, "test")
        with self.assertRaises(ValueError):
            validate_and_clamp_bbox([100, 10, 50, 50], 1280, 720, "test")
        with self.assertRaises(ValueError):
            validate_and_clamp_bbox([10, 10, 12, 50], 1280, 720, "test")

        # Priority boxes placed first must win over overlapping untouched proposals
        kept, dropped = _dedup_boxes(
            [
                {"cls": 0, "bbox": [100.0, 100.0, 200.0, 200.0], "src": "new"},
                {"cls": 0, "bbox": [102.0, 102.0, 202.0, 202.0], "src": "old"},
            ]
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(dropped, 1)
        self.assertEqual(kept[0]["src"], "new")

    def test_crop5_includes_013_and_poly_boundary(self) -> None:
        crop5 = [r for r in ZOOM_REGIONS if r[0] == "crop_5_right_far"][0]
        self.assertGreaterEqual(crop5[3], 915)  # covers LC2-E-013 head_poly (888) & ref (910)
        # Touching boundary (min_y == y2) must NOT be counted as inside
        self.assertFalse(_poly_in_rect([[400, 95], [450, 95], [450, 120], [400, 120]], 365, 0, 668, 95))

    def test_val_split_contiguous_blocks(self) -> None:
        val_frames = [i for i in range(1, 176) if _is_val_frame(i)]
        self.assertEqual(len(val_frames), 36)  # 3 x 12-frame contiguous blocks (~20.6%)

    def test_commit_audit_stale_and_pro_overwrite_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mini_repo(root)
            prepare_frame_kit(1, repo_root=root)

            dec_p = root / "dec.json"
            dec_p.write_text(
                json.dumps(
                    {
                        "frame_index": 1,
                        "seat_states": {"LC2-E-013": 0, "LC2-E-108": 1},
                        "drop_proposal_ids": [],
                        "add_boxes": [],
                    }
                ),
                encoding="utf-8",
            )
            res = commit_frame_label(1, dec_p, repo_root=root)
            self.assertEqual(res["status"], "OK")

            # Unknown proposal ID must raise ValueError
            bad_dec = root / "bad_dec.json"
            bad_dec.write_text(
                json.dumps({"seat_states": {"LC2-E-013": 0, "LC2-E-108": 1}, "drop_proposal_ids": [999]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                commit_frame_label(1, bad_dec, repo_root=root)

            # Merge must refuse unaudited frame by default
            with self.assertRaises(RuntimeError):
                merge_and_finalize(repo_root=root)

            # Pro audit pass 1 + retry pass 2 on same kit must succeed
            prepare_audit_kit(1, repo_root=root)
            patch_p = root / "patch.json"
            patch_p.write_text(
                json.dumps(
                    {
                        "frame_index": 1,
                        "seat_overrides": {"LC2-E-013": 1},
                        "add_boxes": [{"cls": 0, "bbox": [850, 62, 888, 82]}],
                    }
                ),
                encoding="utf-8",
            )
            ares = apply_audit_patch(1, patch_p, repo_root=root)
            self.assertTrue(ares["pro_audited"])
            self.assertEqual(ares["warnings"]["person_seat_without_box"], [])

            # Same worker retrying patch after fixing a note must still succeed
            ares2 = apply_audit_patch(1, patch_p, repo_root=root)
            self.assertEqual(ares2["status"], "OK")

            # Draft commit must now REFUSE overwriting a pro_audited frame!
            with self.assertRaises(RuntimeError):
                commit_frame_label(1, dec_p, repo_root=root)

            # External modification to seat_gt must trigger stale audit_kit rejection!
            gt_f = root / "data/pic_clean_labeled/seat_gt/frame_001.json"
            gt_f.write_text(gt_f.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                apply_audit_patch(1, patch_p, repo_root=root)

            # Merge now succeeds & produces portable data.yaml without absolute path
            msum = merge_and_finalize(repo_root=root)
            self.assertEqual(msum["completed_frames"], 1)
            self.assertEqual(msum["unaudited_frames"], 0)
            yaml_txt = (root / "data/pic_clean_labeled/data.yaml").read_text(encoding="utf-8")
            self.assertNotIn("path:", yaml_txt)

            # Build tile-augmented fine-tuning dataset (1 train -> 1 full + 4 tiles = 5 images, 0 val leakage)
            ft_sum = build_finetune_dataset(repo_root=root, include_train_tiles=True, pack_tar=False)
            self.assertEqual(ft_sum["train_full_images"], 1)
            self.assertEqual(ft_sum["train_tile_images"], 4)
            self.assertEqual(ft_sum["train_total_images"], 5)
            self.assertEqual(ft_sum["val_full_images"], 0)
            ft_yaml = (root / "data/pic_clean_finetune/data.yaml").read_text(encoding="utf-8")
            self.assertIn("train: images/train", ft_yaml)
            self.assertNotIn("path:", ft_yaml)

    def test_crop_boxes_to_tile_and_two_class_inference_extract(self) -> None:
        # Box 0 fully inside tile, Box 1 mostly clipped (<30% visible -> dropped), Box 2 outside
        boxes = [
            (0, 100.0, 200.0, 180.0, 320.0),
            (1, 610.0, 200.0, 710.0, 260.0),  # only 20% inside x<=630
            (0, 900.0, 200.0, 960.0, 300.0),
        ]
        cropped = crop_boxes_to_tile(boxes, 0, 180, 630, 680, min_visible_frac=0.30)
        self.assertEqual(len(cropped), 1)
        self.assertEqual(cropped[0], (0, 100.0, 20.0, 180.0, 140.0))

        # Verify custom 2-class model detection & prediction extraction
        class _DummyModel:
            names = {0: "person", 1: "personal_item"}

        class _DummyArr:
            def __init__(self, arr):
                self._arr = np.array(arr)
            def cpu(self): return self
            def numpy(self): return self._arr

        class _DummyBoxes:
            def __init__(self):
                self.xyxy = _DummyArr([[10.0, 20.0, 50.0, 80.0], [100.0, 110.0, 140.0, 150.0]])
                self.conf = _DummyArr([0.91, 0.77])
                self.cls = _DummyArr([0, 1])
            def __len__(self): return 2

        class _DummyPred:
            boxes = _DummyBoxes()

        self.assertTrue(_is_custom_two_class_model(_DummyModel()))
        dets = _extract_preds(_DummyPred(), ox=10, oy=20, is_two_class=True)
        self.assertEqual([d["category"] for d in dets], ["person", "personal_item"])
        self.assertEqual([d["label"] for d in dets], ["person", "personal_item"])
        self.assertEqual(dets[0]["bbox"], [20.0, 40.0, 60.0, 100.0])

        # Verify train_yolo11_ft._extract_metrics helper
        class _DummyBoxMetrics:
            map50 = 0.87654
            map = 0.65432
            mp = 0.91234
            mr = 0.81234

        class _DummyRes:
            box = _DummyBoxMetrics()

        self.assertEqual(
            _extract_metrics(_DummyRes()),
            {"mAP50": 0.8765, "mAP50_95": 0.6543, "precision": 0.9123, "recall": 0.8123},
        )

    def test_val_split_zero_leakage_and_ft_val_accuracy(self) -> None:
        """Frame 31 (in VAL_FRAME_RANGES) must land ONLY in val, never tiled into train, and report val_accuracy."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mini_repo(root)
            img = np.full((720, 1280, 3), 240, dtype=np.uint8)
            f31_rel = "data/pic_clean/2026-10-29_10-35-00_031.jpg"
            cv2.imwrite(str(root / f31_rel), img)

            manifest = json.loads((root / "data/cleaned/c200_frames_manifest.json").read_text(encoding="utf-8"))
            manifest["frames"].append({"frame_index": 31, "timestamp": "2026-10-29T10:35:00", "clean_file": f31_rel})
            (root / "data/cleaned/c200_frames_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            vis = json.loads((root / "data/cleaned/c200_vision_yolo11x.json").read_text(encoding="utf-8"))
            vis["frames"].append(
                {
                    "frame_index": 31,
                    "timestamp": "2026-10-29T10:35:00",
                    "clean_file": f31_rel,
                    "detections": [],
                    "seat_states": {
                        "LC2-E-013": {"vision_state": 0, "confidence": 1.0},
                        "LC2-E-108": {"vision_state": 0, "confidence": 1.0},
                    },
                }
            )
            (root / "data/cleaned/c200_vision_yolo11x.json").write_text(json.dumps(vis), encoding="utf-8")
            (root / "data/cleaned/c200_vision_yolo11x_ft.json").write_text(json.dumps(vis), encoding="utf-8")

            # Frame 1 via full prepare->commit->audit path (train split)
            prepare_frame_kit(1, repo_root=root)
            dec_1 = root / "dec_1.json"
            dec_1.write_text(
                json.dumps({"frame_index": 1, "seat_states": {"LC2-E-013": 0, "LC2-E-108": 1}}),
                encoding="utf-8",
            )
            commit_frame_label(1, dec_1, repo_root=root)
            prepare_audit_kit(1, repo_root=root)
            p_1 = root / "patch_1.json"
            p_1.write_text(json.dumps({"frame_index": 1}), encoding="utf-8")
            apply_audit_patch(1, p_1, repo_root=root)

            # Frame 31 directly written as pro_audited (val split in VAL_FRAME_RANGES)
            stem31 = "2026-10-29_10-35-00_031"
            cv2.imwrite(str(root / f"data/pic_clean_labeled/images/{stem31}.jpg"), img)
            (root / f"data/pic_clean_labeled/labels/{stem31}.txt").write_text("", encoding="utf-8")
            (root / "data/pic_clean_labeled/seat_gt/frame_031.json").write_text(
                json.dumps(
                    {
                        "frame_index": 31,
                        "timestamp": "2026-10-29T10:35:00",
                        "stem": stem31,
                        "clean_file": f31_rel,
                        "label_file": f"data/pic_clean_labeled/labels/{stem31}.txt",
                        "seat_states": {"LC2-E-013": 0, "LC2-E-108": 0},
                        "pro_audited": True,
                    }
                ),
                encoding="utf-8",
            )

            merge_and_finalize(repo_root=root)
            ft_sum = build_finetune_dataset(repo_root=root, include_train_tiles=True, pack_tar=False)
            self.assertEqual(ft_sum["train_full_images"], 1)
            self.assertEqual(ft_sum["train_tile_images"], 4)
            self.assertEqual(ft_sum["val_full_images"], 1)
            train_stems = [p.name for p in (root / "data/pic_clean_finetune/images/train").glob("*.jpg")]
            self.assertFalse(any("_031" in name for name in train_stems))

            rep = evaluate_models_against_ground_truth(root / "data/cleaned")
            self.assertIn("yolo11x_ft", rep["models"])
            self.assertEqual(rep["models"]["yolo11x_ft"]["val_samples"], 2)
            self.assertEqual(rep["models"]["yolo11x_ft"]["val_accuracy"], 1.0)

    def test_supplemental_per_frame_accuracy_covers_non_benchmark_frames(self) -> None:
        """When seat_gt has unaudited frames, aggregate metrics stay on benchmark GT while per_frame covers all frames."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mini_repo(root)
            img = np.full((720, 1280, 3), 240, dtype=np.uint8)
            f2_rel = "data/pic_clean/2026-10-29_08-10-43_002.jpg"
            cv2.imwrite(str(root / f2_rel), img)

            manifest = json.loads((root / "data/cleaned/c200_frames_manifest.json").read_text(encoding="utf-8"))
            manifest["frames"].append({"frame_index": 2, "timestamp": "2026-10-29T08:10:43", "clean_file": f2_rel})
            (root / "data/cleaned/c200_frames_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            vis = json.loads((root / "data/cleaned/c200_vision_yolo11x.json").read_text(encoding="utf-8"))
            vis["frames"].append(
                {
                    "frame_index": 2,
                    "timestamp": "2026-10-29T08:10:43",
                    "clean_file": f2_rel,
                    "detections": [],
                    "seat_states": {
                        "LC2-E-013": {"vision_state": 0, "confidence": 1.0},
                        "LC2-E-108": {"vision_state": 0, "confidence": 1.0},
                    },
                }
            )
            (root / "data/cleaned/c200_vision_yolo11x.json").write_text(json.dumps(vis), encoding="utf-8")

            # Benchmark batch only labels Frame 1 (100% accuracy: 2/2)
            (root / "data/cleaned/gt_batch_01.json").write_text(
                json.dumps({"1": {"LC2-E-013": 0, "LC2-E-108": 1}}),
                encoding="utf-8",
            )
            # seat_gt has Frame 1 (pro_audited) + Frame 2 (unaudited draft, 1/2 matched; LC2-E-013=2 sanitized to 0)
            seat_gt_dir = root / "data/pic_clean_labeled/seat_gt"
            seat_gt_dir.mkdir(parents=True)
            (seat_gt_dir / "frame_001.json").write_text(
                json.dumps({"frame_index": 1, "pro_audited": True, "seat_states": {"LC2-E-013": 0, "LC2-E-108": 1}}),
                encoding="utf-8",
            )
            (seat_gt_dir / "frame_002.json").write_text(
                json.dumps({"frame_index": 2, "seat_states": {"LC2-E-013": 2, "LC2-E-108": 1}}),
                encoding="utf-8",
            )

            rep = evaluate_models_against_ground_truth(root / "data/cleaned", require_pro_audited=True)
            self.assertEqual(rep["total_labeled_frames"], 1)
            self.assertEqual(rep["per_frame_coverage"], 2)
            m = rep["models"]["yolo11x"]
            # Aggregate KPI strictly follows benchmark Frame 1 (2/2 = 1.0)
            self.assertEqual(m["total_samples"], 2)
            self.assertEqual(m["accuracy"], 1.0)
            # per_frame covers BOTH Frame 1 (benchmark) and Frame 2 (supplemental seat_gt_draft)
            self.assertEqual(list(m["per_frame"].keys()), ["1", "2"])
            self.assertEqual(m["per_frame"]["1"]["gt_source"], "benchmark")
            self.assertEqual(m["per_frame"]["1"]["matched"], 2)
            self.assertEqual(m["per_frame"]["2"]["gt_source"], "seat_gt_draft")
            self.assertEqual(m["per_frame"]["2"]["total"], 2)
            # LC2-E-013 GT=2 sanitized to 0 (matches pred=0), LC2-E-108 GT=1 != pred=0 -> 1/2
            self.assertEqual(m["per_frame"]["2"]["matched"], 1)
            self.assertEqual(m["per_frame"]["2"]["accuracy"], 0.5)

    def test_complete_human_gt_file_supersedes_legacy_batches(self) -> None:
        """A complete frame-level GT bundle wins over sparse legacy benchmark batches."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mini_repo(root)
            # Legacy benchmark batch conflicts with the human GT (LC2-E-013: batch=1, human=0)
            (root / "data/cleaned/gt_batch_01.json").write_text(
                json.dumps({"1": {"LC2-E-013": 1, "LC2-E-108": 1}}),
                encoding="utf-8",
            )
            (root / "data/cleaned/c200_ground_truth.json").write_text(
                json.dumps(
                    {
                        "benchmark_frames": [1],
                        "total_labeled_frames": 1,
                        "monitored_seats_per_frame": 2,
                        "total_seat_frame_samples": 2,
                        "frames": {"1": {"LC2-E-013": 0, "LC2-E-108": 1, "LC2-E-999": 2}},
                    }
                ),
                encoding="utf-8",
            )

            rep = evaluate_models_against_ground_truth(root / "data/cleaned")
            m = rep["models"]["yolo11x"]
            self.assertEqual(rep["total_labeled_frames"], 1)
            # Non-ROI seat is filtered; human GT (2/2) wins over the legacy batch (1/2)
            self.assertEqual(m["total_samples"], 2)
            self.assertEqual(m["accuracy"], 1.0)
            self.assertEqual(m["per_frame"]["1"]["gt_source"], "human_gt")
            # The canonical GT payload is sanitized to monitored ROI seats
            canonical = json.loads((root / "data/cleaned/c200_ground_truth.json").read_text(encoding="utf-8"))
            self.assertNotIn("LC2-E-999", canonical["frames"]["1"])

    def test_c200_explicit_core_seats_and_eval_precedence(self) -> None:
        """C200 core zone is exactly 43 seats (011-024 + 079-102 + 104-108) and explicit is_core overrides depth_rank."""
        from adapters.c200_replay.evaluate_accuracy import _is_core_seat
        from adapters.c200_replay.roi_config import build_c200_roi_config

        cfg = build_c200_roi_config()
        expected_core = (
            {f"LC2-E-{i:03d}" for i in range(11, 25)}
            | {f"LC2-E-{i:03d}" for i in range(79, 103)}
            | {f"LC2-E-{i:03d}" for i in range(104, 109)}
        )
        actual_core = {sid for sid, spec in cfg["seats"].items() if _is_core_seat(spec)}
        self.assertEqual(len(expected_core), 43)
        self.assertEqual(cfg["summary"]["core_seats"], 43)
        self.assertEqual(actual_core, expected_core)
        # Explicit is_core flag takes precedence over depth_rank fallback
        self.assertTrue(_is_core_seat({"is_core": True, "depth_rank": 10}))
        self.assertFalse(_is_core_seat({"is_core": False, "depth_rank": 99}))
        self.assertTrue(_is_core_seat({"depth_rank": 44}))
        self.assertFalse(_is_core_seat({"depth_rank": 43}))

    def test_filter_ft_detections_thresholds(self) -> None:
        from adapters.c200_replay.run_yolo_baseline import (
            FT_MIN_ITEM_CONF,
            FT_MIN_PERSON_CONF,
            _filter_ft_detections,
        )

        raw = [
            {"category": "person", "label": "person", "conf": FT_MIN_PERSON_CONF - 0.01, "bbox": [0, 0, 10, 10]},
            {"category": "person", "label": "person", "conf": FT_MIN_PERSON_CONF, "bbox": [0, 0, 10, 10]},
            {"category": "personal_item", "label": "personal_item", "conf": FT_MIN_ITEM_CONF - 0.01, "bbox": [0, 0, 10, 10]},
            {"category": "personal_item", "label": "personal_item", "conf": FT_MIN_ITEM_CONF, "bbox": [0, 0, 10, 10]},
        ]
        kept = _filter_ft_detections(raw)
        self.assertEqual(len(kept), 2)
        self.assertEqual([d["category"] for d in kept], ["person", "personal_item"])


if __name__ == "__main__":
    unittest.main()
