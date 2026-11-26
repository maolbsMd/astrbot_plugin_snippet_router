"""Unit tests for wake_guard (F6) and bounded multimodal media collector (F7)."""

from __future__ import annotations

import base64
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

if __package__ is None:
    _repo_root = Path(__file__).resolve().parent.parent
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

import tests  # noqa: F401, E402  -- initializes isolated ASTRBOT_ROOT before astrbot imports

from astrbot.api.event import AstrMessageEvent  # noqa: E402
from astrbot.api.message_components import (  # noqa: E402
    At,
    AtAll,
    Image,
    Plain,
    Record,
    Reply,
)
from astrbot.core.platform.astrbot_message import (  # noqa: E402
    AstrBotMessage,
    MessageMember,
)
from astrbot.core.platform.message_type import MessageType  # noqa: E402
from astrbot.core.platform.platform_metadata import PlatformMetadata  # noqa: E402

from router_core import (  # noqa: E402
    MAX_MEDIA_BLOCKS,
    MAX_MEDIA_TOTAL_BYTES,
    addressed_to_bot,
    collect_media,
    has_routable_media,
    parse_config,
    should_route,
)


def _make_event(
    *,
    message_str: str = "",
    components: list | None = None,
    private: bool = True,
    self_id: str = "10001",
    is_wake: bool = False,
) -> AstrMessageEvent:
    msg = AstrBotMessage()
    msg.type = MessageType.FRIEND_MESSAGE if private else MessageType.GROUP_MESSAGE
    msg.self_id = self_id
    msg.session_id = "sess_1" if private else "group_1"
    msg.message_id = "msg_1"
    msg.sender = MessageMember(user_id="user_9", nickname="Alice")
    msg.message = list(components) if components is not None else []
    msg.message_str = message_str
    msg.group_id = "" if private else "group_1"
    meta = PlatformMetadata(name="test", description="test", id="test_plat")
    event = AstrMessageEvent(
        message_str=message_str,
        message_obj=msg,
        platform_meta=meta,
        session_id=msg.session_id,
    )
    event.is_wake = is_wake
    return event


Audio = type("Audio", (), {"type": "Audio"})


class _DummyLogger:
    def __init__(self) -> None:
        self.debugs: list[str] = []
        self.warnings: list[str] = []

    def debug(self, msg: str, *args) -> None:
        self.debugs.append(msg % args if args else msg)

    def warning(self, msg: str, *args) -> None:
        self.warnings.append(msg % args if args else msg)


class TestWakeGuard(unittest.TestCase):
    def test_has_routable_media_top_level_and_reply_chain(self) -> None:
        ev_plain = _make_event(message_str="hi", components=[Plain(text="hi")])
        self.assertFalse(has_routable_media(ev_plain))

        ev_img = _make_event(components=[Image(file="a.png")])
        self.assertTrue(has_routable_media(ev_img))

        ev_rec = _make_event(components=[Record(file="v.wav")])
        self.assertTrue(has_routable_media(ev_rec))

        ev_audio = _make_event(components=[Audio()])
        self.assertTrue(has_routable_media(ev_audio))

        ev_reply_img = _make_event(
            components=[Reply(id="r1", sender_id="99", chain=[Image(file="q.png")])]
        )
        self.assertTrue(has_routable_media(ev_reply_img))

        # MagicMock(spec=Image) is recognized via __class__.__mro__
        mock_img = MagicMock(spec=Image)
        mock_img.type = "Image"
        ev_mock_img = _make_event(components=[mock_img])
        self.assertTrue(has_routable_media(ev_mock_img))

        # Non-sequence message_obj.message is safe
        ev_broken = _make_event(components=[])
        ev_broken.message_obj.message = "not_a_sequence"  # type: ignore[assignment]
        self.assertFalse(has_routable_media(ev_broken))

    def test_addressed_to_bot_variants_and_guards(self) -> None:
        # At with int qq & str self_id
        ev_at_int = _make_event(
            private=False,
            self_id="10001",
            components=[At(qq=10001), Plain(text=" hi")],
        )
        self.assertTrue(addressed_to_bot(ev_at_int))

        # At other user -> False
        ev_at_other = _make_event(
            private=False,
            self_id="10001",
            components=[At(qq=20002), Plain(text=" hi")],
        )
        self.assertFalse(addressed_to_bot(ev_at_other))

        # AtAll and At(qq="all")
        self.assertTrue(
            addressed_to_bot(_make_event(private=False, components=[AtAll()]))
        )
        self.assertTrue(
            addressed_to_bot(_make_event(private=False, components=[At(qq="all")]))
        )

        # Reply to bot sender_id
        ev_reply_bot = _make_event(
            private=False,
            self_id="10001",
            components=[Reply(id="1", sender_id=10001, chain=[])],
        )
        self.assertTrue(addressed_to_bot(ev_reply_bot))

        # Reply default sender_id=0 with empty self_id must NOT false-positive
        ev_empty_self = _make_event(
            private=False,
            self_id="",
            components=[At(qq=""), Reply(id="1", sender_id=0, chain=[])],
        )
        self.assertFalse(addressed_to_bot(ev_empty_self))

        # Reply.chain containing At(bot)
        ev_reply_at = _make_event(
            private=False,
            self_id="10001",
            components=[
                Reply(id="1", sender_id="999", chain=[At(qq="10001"), Plain(text="q")])
            ],
        )
        self.assertTrue(addressed_to_bot(ev_reply_at))

        # Plain wake prefix even after WakingCheckStage stripped event.message_str
        ev_prefix_plain = _make_event(
            private=False,
            message_str="查天气",
            components=[Plain(text="  /bot 查天气")],
        )
        self.assertTrue(addressed_to_bot(ev_prefix_plain, wake_prefixes=["/bot"]))

        # Guard against [""] or empty string wake_prefixes
        ev_no_wake = _make_event(
            private=False,
            message_str="普通消息",
            components=[Plain(text="普通消息")],
        )
        self.assertFalse(addressed_to_bot(ev_no_wake, wake_prefixes=[""]))
        self.assertFalse(addressed_to_bot(ev_no_wake, wake_prefixes=""))  # type: ignore[arg-type]

        # Fallback to event.message_str when Plain text is empty
        ev_fallback_str = _make_event(
            private=False,
            message_str="  小助手 帮我看看",
            components=[],
        )
        self.assertTrue(addressed_to_bot(ev_fallback_str, wake_prefixes="小助手"))

        # get_self_id raises -> still checks AtAll / wake_prefixes safely
        ev_err_self = _make_event(
            private=False,
            components=[Plain(text="bot hello")],
        )
        ev_err_self.get_self_id = MagicMock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
        self.assertFalse(addressed_to_bot(ev_err_self, wake_prefixes=()))
        self.assertTrue(addressed_to_bot(ev_err_self, wake_prefixes=("bot",)))

    def test_should_route_pure_media_commands_and_group_guards(self) -> None:
        cfg = parse_config({})

        # Empty message + no media -> skipped
        ok, msg, has_media = should_route(_make_event(message_str="   ", components=[]), cfg)
        self.assertEqual((ok, msg, has_media), (False, "", False))

        # Pure image in private chat -> routed! (Fixes legacy line 700 bug)
        ev_priv_img = _make_event(
            message_str="",
            private=True,
            components=[Image(file="photo.png")],
        )
        self.assertEqual(should_route(ev_priv_img, cfg), (True, "", True))

        # Pure reply-audio in private chat -> routed!
        ev_priv_reply_audio = _make_event(
            message_str="",
            private=True,
            components=[Reply(id="1", sender_id="99", chain=[Record(file="a.wav")])],
        )
        self.assertEqual(should_route(ev_priv_reply_audio, cfg), (True, "", True))

        # Slash command with attached media -> skipped when skip_commands=True
        ev_cmd_media = _make_event(
            message_str=" /reset",
            private=True,
            components=[Image(file="photo.png")],
        )
        self.assertEqual(should_route(ev_cmd_media, cfg), (False, "/reset", True))

        cfg_no_skip = parse_config({"skip_commands": False})
        self.assertEqual(should_route(ev_cmd_media, cfg_no_skip), (True, "/reset", True))

        # Group chat: is_wake=False -> skipped
        ev_grp_unwoken = _make_event(
            message_str="",
            private=False,
            is_wake=False,
            components=[Image(file="a.png")],
        )
        self.assertEqual(should_route(ev_grp_unwoken, cfg), (False, "", True))

        # Group chat: is_wake=True but unaddressed -> skipped
        ev_grp_unaddressed = _make_event(
            message_str="",
            private=False,
            is_wake=True,
            components=[Image(file="a.png")],
        )
        self.assertEqual(should_route(ev_grp_unaddressed, cfg), (False, "", True))

        # Group chat: is_wake=True and @bot pure-image -> routed!
        ev_grp_at_img = _make_event(
            message_str="",
            private=False,
            is_wake=True,
            self_id="10001",
            components=[At(qq=10001), Image(file="a.png")],
        )
        self.assertEqual(should_route(ev_grp_at_img, cfg), (True, "", True))

        # Group chat: only_wake_in_group=False -> routed even when is_wake=False
        cfg_grp_all = parse_config({"only_wake_in_group": False})
        self.assertEqual(should_route(ev_grp_unwoken, cfg_grp_all), (True, "", True))

        # Missing/non-sequence message_obj.message -> conservative True when is_wake=True
        ev_missing_comps = _make_event(
            message_str="hello",
            private=False,
            is_wake=True,
            components=[],
        )
        ev_missing_comps.message_obj.message = None  # type: ignore[assignment]
        self.assertEqual(should_route(ev_missing_comps, cfg), (True, "hello", False))

        # is_private_chat raising -> conservative True
        ev_priv_err = _make_event(message_str="hi", private=False)
        ev_priv_err.is_private_chat = MagicMock(side_effect=RuntimeError("bad"))  # type: ignore[method-assign]
        self.assertEqual(should_route(ev_priv_err, cfg), (True, "hi", False))


class TestCollectMedia(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_and_invalid_max_mb_return_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "a.png"
            img_path.write_bytes(b"pngdata")
            ev = _make_event(components=[Image(file=str(img_path))])

            self.assertEqual(await collect_media(ev, enabled=False, max_mb=10.0), [])
            self.assertEqual(await collect_media(ev, enabled=True, max_mb=0.0), [])
            self.assertEqual(await collect_media(ev, enabled=True, max_mb=-1.0), [])
            self.assertEqual(await collect_media(ev, enabled=True, max_mb=True), [])  # type: ignore[arg-type]
            self.assertEqual(await collect_media(ev, enabled=True, max_mb=float("nan")), [])

    async def test_local_files_and_reply_chain_without_invoking_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            png_path = Path(tmpdir) / "pic.png"
            amr_path = Path(tmpdir) / "voice.amr"
            silk_path = Path(tmpdir) / "voice.silk"
            unknown_path = Path(tmpdir) / "clip.customext"
            png_path.write_bytes(b"\x89PNG\r\n\x1a\n")
            amr_path.write_bytes(b"#!AMR\n1234")
            silk_path.write_bytes(b"#!SILK_V3")
            unknown_path.write_bytes(b"12345")

            rec_amr = Record(file=str(amr_path))
            # Ensure Record.convert_to_file_path (which invokes ffmpeg) is NEVER called for existing local files
            with patch.object(
                Record,
                "convert_to_file_path",
                side_effect=AssertionError("must not invoke ffmpeg/convert_to_file_path"),
            ):
                ev = _make_event(
                    components=[
                        Image(file=str(png_path)),
                        Reply(
                            id="1",
                            sender_id="2",
                            chain=[
                                rec_amr,
                                Record(file=str(silk_path)),
                                Image(file=str(unknown_path)),
                            ],
                        ),
                    ]
                )
                blocks = await collect_media(ev, enabled=True, max_mb=5.0)

            self.assertEqual(len(blocks), 4)
            self.assertEqual(blocks[0].mime_type, "image/png")
            self.assertEqual(base64.b64decode(blocks[0].data_b64), b"\x89PNG\r\n\x1a\n")
            self.assertEqual(blocks[1].mime_type, "audio/amr")
            self.assertEqual(blocks[2].mime_type, "audio/silk")
            self.assertEqual(blocks[3].mime_type, "image/jpeg")

    async def test_ssrf_guard_skips_http_without_downloading(self) -> None:
        log = _DummyLogger()
        with patch.object(
            Image,
            "convert_to_file_path",
            side_effect=AssertionError("must not download http URL"),
        ):
            ev = _make_event(
                components=[
                    Image(file="https://evil.example/a.png"),
                    Image(file="", url="http://169.254.169.254/latest/meta-data"),
                ]
            )
            blocks = await collect_media(ev, enabled=True, max_mb=5.0, logger=log)
        self.assertEqual(blocks, [])

        # Even if a stub's convert_to_file_path() returns an http URL, it is rejected
        stub = MagicMock(spec=Image)
        stub.type = "Image"
        stub.convert_to_file_path.return_value = "https://remote.example/img.png"
        ev2 = _make_event(components=[stub])
        self.assertEqual(await collect_media(ev2, enabled=True, max_mb=5.0), [])

    async def test_data_uri_validation_and_convert_fallback(self) -> None:
        raw_bytes = b"hello-image"
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        valid_data_uri = f"data:image/webp;base64,{b64}"
        non_b64_uri = "data:image/png;charset=utf-8,hello"
        bad_b64_uri = "data:image/png;base64,not*valid*base64!"

        with tempfile.TemporaryDirectory() as tmpdir:
            file_uri_target = Path(tmpdir) / "from_convert.wav"
            file_uri_target.write_bytes(b"RIFFWAVE")

            stub = MagicMock(spec=Record)
            stub.type = "Record"
            stub.convert_to_file_path.return_value = file_uri_target.as_uri()

            ev = _make_event(
                components=[
                    Image(file=valid_data_uri),
                    Image(file=non_b64_uri),
                    Image(file=bad_b64_uri),
                    stub,
                ]
            )
            blocks = await collect_media(ev, enabled=True, max_mb=1.0)

        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].mime_type, "image/webp")
        self.assertEqual(blocks[0].size_bytes, len(raw_bytes))
        self.assertEqual(blocks[1].mime_type, "audio/wav")
        self.assertEqual(blocks[1].size_bytes, 8)

    async def test_per_file_cap_skips_and_continues_and_total_cap_stops(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # max_mb = 0.001 -> max_bytes = 1048 bytes
            big = Path(tmpdir) / "big.png"
            small = Path(tmpdir) / "small.png"
            empty = Path(tmpdir) / "empty.png"
            subdir = Path(tmpdir) / "adir"
            subdir.mkdir()

            big.write_bytes(b"x" * 2048)
            small.write_bytes(b"ok")
            empty.write_bytes(b"")

            ev = _make_event(
                components=[
                    Image(file=str(subdir)),
                    Image(file=str(empty)),
                    Image(file=str(big)),
                    Image(file=str(small)),
                ]
            )
            blocks = await collect_media(ev, enabled=True, max_mb=0.001)
            self.assertEqual(len(blocks), 1)
            self.assertEqual(blocks[0].size_bytes, 2)

            # Enforce MAX_MEDIA_BLOCKS = 4
            five = []
            for idx in range(5):
                p = Path(tmpdir) / f"f{idx}.jpg"
                p.write_bytes(b"img")
                five.append(Image(file=str(p)))
            blocks_capped = await collect_media(
                _make_event(components=five), enabled=True, max_mb=5.0
            )
            self.assertEqual(len(blocks_capped), MAX_MEDIA_BLOCKS)

            # Enforce MAX_MEDIA_TOTAL_BYTES = 14 MiB
            each_6mb = 6 * 1024 * 1024
            big_files = []
            for idx in range(3):
                p = Path(tmpdir) / f"m{idx}.png"
                p.write_bytes(b"a" * each_6mb)
                big_files.append(Image(file=str(p)))
            blocks_total = await collect_media(
                _make_event(components=big_files), enabled=True, max_mb=10.0
            )
            self.assertEqual(len(blocks_total), 2)
            self.assertLessEqual(
                sum(b.size_bytes for b in blocks_total), MAX_MEDIA_TOTAL_BYTES
            )


if __name__ == "__main__":
    unittest.main()
