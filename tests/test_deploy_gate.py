from __future__ import annotations

import unittest

from scripts.deploy import (
    evaluate_evolution_gate,
    parse_remote_evolution_payload,
)


class TestDeployEvolutionGate(unittest.TestCase):
    def test_gate_passes_when_zero_pending(self) -> None:
        items = parse_remote_evolution_payload({"false_positives": [], "user_feedback": []})
        self.assertEqual(items, [])
        allowed, msg = evaluate_evolution_gate(items)
        self.assertTrue(allowed)
        self.assertIn("通过", msg)

    def test_gate_blocks_pending_and_elevates_legacy_record_with_internal_guidance(self) -> None:
        payload = {
            "false_positives": [
                {
                    "report_id": "FP-LEGACY-072",
                    "reported_at": "2026-12-09T02:39:32+08:00",
                    "trust_level": None,
                    "evolution_status": "PENDING",
                    "reject_reason": "072明显有人",
                    "internal_guidance": "可处理",
                    "ticket": {"ticket_id": "TK-0048", "seat_id": "LC2-E-072"},
                    "context": {"frame_index": 80},
                }
            ],
            "user_feedback": [
                {
                    "feedback_id": "FB-EXT-1",
                    "submitted_at": "2026-12-09T03:00:00+08:00",
                    "trust_level": "EXTERNAL",
                    "evolution_status": "PENDING",
                    "category": "UX",
                    "title": "字号太小",
                    "description": "移动端字号偏小",
                    "internal_guidance": "",
                }
            ],
        }
        items = parse_remote_evolution_payload(payload)
        self.assertEqual(len(items), 2)
        self.assertTrue(items[0].effective_internal)
        self.assertEqual(items[0].internal_guidance, "可处理")
        self.assertFalse(items[1].effective_internal)

        allowed, msg = evaluate_evolution_gate(items)
        self.assertFalse(allowed)
        self.assertIn("部署已阻断", msg)
        self.assertIn("FP-LEGACY-072", msg)
        self.assertIn("内部处理建议：可处理", msg)
        self.assertIn("内部高可信", msg)
        self.assertIn("外部访客", msg)

        # Explicit override reason unlocks with warning
        allowed_override, msg_override = evaluate_evolution_gate(
            items, allow_pending_reason="用户明确授权先行热修复"
        )
        self.assertTrue(allowed_override)
        self.assertIn("显式授权跳过", msg_override)


if __name__ == "__main__":
    unittest.main()
