"""Unit tests for conversation state text assembly (F8)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

if __package__ is None:
    _repo_root = Path(__file__).resolve().parent.parent
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

import tests  # noqa: F401, E402

from router_core import MAX_STATE_CHARS, MediaBlock, build_state_text  # noqa: E402


class TestStateBuilder(unittest.TestCase):
    def test_share_context_off_and_last_agent_and_user_input(self) -> None:
        history = [
            {"role": "user", "content": "old message"},
            {"role": "assistant", "content": "old reply"},
        ]
        state = build_state_text(
            user_msg="帮我写个单元测试",
            has_media=False,
            media_blocks=(),
            history=history,
            history_rounds=2,
            share_context=False,
            last_agent="coder",
        )
        self.assertNotIn("old message", state)
        self.assertIn("上一轮由代理[coder]回答", state)
        self.assertTrue(state.endswith("用户当前输入: 帮我写个单元测试"))

    def test_checkpoint_filtering_before_slicing_and_json_string_history(self) -> None:
        # 2 real turns interleaved with _checkpoint entries (AstrBot 4.29 format)
        history_list = [
            {"role": "user", "content": "turn1-u"},
            {"role": "assistant", "content": "turn1-a"},
            {"role": "_checkpoint", "content": {"id": "cp1"}},
            {"role": "user", "content": "turn2-u"},
            {"role": "assistant", "content": "turn2-a"},
            {"role": "_checkpoint", "content": {"id": "cp2"}},
        ]
        history_json = json.dumps(history_list, ensure_ascii=False)

        state = build_state_text(
            user_msg="turn3",
            has_media=False,
            media_blocks=(),
            history=history_json,
            history_rounds=2,
            share_context=True,
            last_agent=None,
        )
        self.assertNotIn("_checkpoint", state)
        self.assertIn("user: turn1-u", state)
        self.assertIn("assistant: turn1-a", state)
        self.assertIn("user: turn2-u", state)
        self.assertIn("assistant: turn2-a", state)

        # Malformed JSON string history is safely ignored
        state_bad_json = build_state_text(
            user_msg="hello",
            has_media=False,
            media_blocks=(),
            history="{broken json",
            history_rounds=2,
            share_context=True,
            last_agent=None,
        )
        self.assertEqual(state_bad_json, "用户当前输入: hello")

    def test_multimodal_list_folding_no_base64_leak(self) -> None:
        secret_b64 = "data:image/png;base64," + ("A" * 200)
        history = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "看看这张图"},
                    {"type": "image_url", "image_url": {"url": secret_b64}},
                    {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,BBBB"}},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "think", "think": "internal chain of thought"},
                    {"type": "text", "text": "收到图片和语音"},
                ],
            },
            # Pure think block -> empty after folding -> filtered out
            {
                "role": "assistant",
                "content": [{"type": "think", "think": "only thinking"}],
            },
        ]
        state = build_state_text(
            user_msg="继续",
            has_media=False,
            media_blocks=(),
            history=history,
            history_rounds=5,
            share_context=True,
            last_agent="",
        )
        self.assertNotIn("AAAA", state)
        self.assertNotIn("BBBB", state)
        self.assertNotIn("internal chain of thought", state)
        self.assertIn("user: 看看这张图 [图片] [语音]", state)
        self.assertIn("assistant: 收到图片和语音", state)

    def test_history_rounds_zero_and_negative(self) -> None:
        history = [
            {"role": "user", "content": f"u{i}"}
            for i in range(120)
        ]
        state_zero = build_state_text(
            user_msg="now",
            has_media=False,
            media_blocks=(),
            history=history,
            history_rounds=0,
            share_context=True,
            last_agent=None,
        )
        self.assertEqual(state_zero, "用户当前输入: now")

        state_neg = build_state_text(
            user_msg="now",
            has_media=False,
            media_blocks=(),
            history=history,
            history_rounds=-1,
            share_context=True,
            last_agent=None,
        )
        # -1 -> MAX_HISTORY_ROUNDS (50) * 2 = 100 entries (u20..u119)
        self.assertNotIn("user: u19\n", state_neg)
        self.assertIn("user: u20\n", state_neg)
        self.assertIn("user: u119", state_neg)

    def test_pure_media_placeholder_never_leaves_trailing_colon(self) -> None:
        img_block = MediaBlock("image/png", "YWJj", 3)
        aud_block = MediaBlock("audio/wav", "YWJj", 3)

        s_img = build_state_text("", True, [img_block], None, 2, False, None)
        self.assertFalse(s_img.endswith(":"))
        self.assertIn("图片", s_img)

        s_aud = build_state_text("", True, [aud_block], None, 2, False, None)
        self.assertFalse(s_aud.endswith(":"))
        self.assertIn("语音", s_aud)

        s_both = build_state_text("", True, [img_block, aud_block], None, 2, False, None)
        self.assertFalse(s_both.endswith(":"))
        self.assertIn("图片", s_both)
        self.assertIn("语音", s_both)

        # Fallback when has_media=True but media_blocks is empty (e.g. jev or skipped HTTP URL)
        s_fallback = build_state_text("   ", True, [], None, 2, False, None)
        self.assertFalse(s_fallback.endswith(":"))
        self.assertIn("图片/语音", s_fallback)

    def test_tail_truncation_respects_max_state_chars(self) -> None:
        huge_msg = ("A" * 4000) + ("B" * 4000) + "_TAIL_ANCHOR"
        state = build_state_text(
            user_msg=huge_msg,
            has_media=False,
            media_blocks=(),
            history=[{"role": "user", "content": "C" * 1000}],
            history_rounds=2,
            share_context=True,
            last_agent="writer",
        )
        self.assertLessEqual(len(state), MAX_STATE_CHARS)
        self.assertTrue(state.startswith("…(已截断)\n"))
        self.assertTrue(state.endswith("_TAIL_ANCHOR"))


if __name__ == "__main__":
    unittest.main()
