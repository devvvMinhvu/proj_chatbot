"""Offline tests for in-memory Piper TTS caching, WAV merging, fallback, and cancellation."""

from __future__ import annotations

import asyncio
import io
import threading
import unittest
from unittest.mock import patch
import wave

from voice import tts_adapter as adapter


def _make_wav_bytes(duration_seconds: float = 0.25, framerate: int = 22050) -> bytes:
    nframes = max(1, round(duration_seconds * framerate))
    pcm = b"\x01\x00" * nframes
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(framerate)
        wav_file.writeframes(pcm)
    return buf.getvalue()


class TestPiperTTSAdapter(unittest.TestCase):
    def setUp(self):
        adapter.clear_memory_cache()

    def tearDown(self):
        adapter.clear_memory_cache()

    def test_in_memory_cache_hit_and_zero_disk_writes(self):
        calls: list[str] = []
        sample_wav = _make_wav_bytes(0.4)

        def fake_synth(text, voice, rate, volume):
            calls.append(voice)
            return sample_wav, 0.4

        with patch.object(adapter, "_synthesize_wav_sync", side_effect=fake_synth):
            first = asyncio.run(adapter.synthesize_text("Giá vàng hôm nay tăng mạnh."))
            second = asyncio.run(adapter.synthesize_text("Giá vàng hôm nay tăng mạnh."))

        self.assertTrue(first.succeeded)
        self.assertEqual(first.api_calls, 1)
        self.assertEqual(first.cache_hits, 0)
        self.assertTrue(second.succeeded)
        self.assertEqual(second.api_calls, 0)
        self.assertEqual(second.cache_hits, 1)
        self.assertEqual(calls, [adapter.DEFAULT_VOICE])
        self.assertEqual(first.mime_type, "audio/wav")

    def test_primary_failure_falls_back_to_secondary_voice(self):
        calls: list[str] = []
        fallback_wav = _make_wav_bytes(0.5)

        def fake_synth(text, voice, rate, volume):
            calls.append(voice)
            if voice == adapter.DEFAULT_VOICE:
                raise RuntimeError("Primary model missing")
            return fallback_wav, 0.5

        with patch.object(adapter, "_synthesize_wav_sync", side_effect=fake_synth):
            result = asyncio.run(
                adapter.synthesize_text(
                    "Bản tin thể thao buổi sáng.",
                    fallback_voice="vi_VN-backup-test",
                )
            )

        self.assertTrue(result.succeeded)
        self.assertEqual(calls, [adapter.DEFAULT_VOICE, "vi_VN-backup-test"])
        self.assertEqual(result.fallback_segments, 1)
        self.assertEqual(result.failed_segments, [])

    def test_default_voice_uses_cake_minh_anh_with_no_fallback(self):
        self.assertEqual(adapter.DEFAULT_VOICE, "vi_VN-csa-voice-piper-v3-medium")
        self.assertEqual(adapter.DEFAULT_SPEAKER_ID, 1)
        self.assertIsNone(adapter.FALLBACK_VOICE)
        spec = adapter._resolve_voice_spec(adapter.DEFAULT_VOICE)
        self.assertEqual(spec.speaker_id, 1)
        self.assertEqual(spec.hf_repo, "CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39")

    def test_synthesize_wav_sync_passes_minh_anh_speaker_config(self):
        captured: list[object] = []

        class _FakePiperVoice:
            def synthesize_wav(self, text, wav_file, syn_config=None):
                captured.append(syn_config)
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(22050)
                wav_file.writeframes(b"\x01\x00" * 4410)

        with patch.object(adapter, "_load_piper_voice", return_value=_FakePiperVoice()):
            wav_bytes, duration = adapter._synthesize_wav_sync(
                "Xin chào Minh Anh.",
                adapter.DEFAULT_VOICE,
            )

        self.assertTrue(wav_bytes)
        self.assertAlmostEqual(duration, 0.2, places=2)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].speaker_id, 1)
        self.assertIsNone(captured[0].noise_scale)
        self.assertIsNone(captured[0].noise_w_scale)

    def test_cache_key_separates_speaker_ids_and_wrapper_forwards_args(self):
        from voice import text_to_speech as tts_wrapper

        self.assertNotEqual(
            adapter._cache_key("Xin chào", adapter.DEFAULT_VOICE, "+0%", "+0%", speaker_id=0),
            adapter._cache_key("Xin chào", adapter.DEFAULT_VOICE, "+0%", "+0%", speaker_id=1),
        )

        with patch.object(
            tts_wrapper,
            "synthesize_text",
            return_value=adapter.TTSResult(audio_bytes=b"RIFF", duration_seconds=0.5),
        ) as mock_synth:
            out_bytes = asyncio.run(
                tts_wrapper.text_to_speech(
                    "Bản tin kinh tế.",
                    voice="v1",
                    rate="-10%",
                    volume="+5%",
                    max_chars=240,
                    fallback_voice="v2",
                )
            )
            self.assertEqual(out_bytes, b"RIFF")
            mock_synth.assert_called_once()
            self.assertEqual(mock_synth.call_args.kwargs["volume"], "+5%")
            self.assertEqual(mock_synth.call_args.kwargs["max_chunk_chars"], 240)
            self.assertEqual(mock_synth.call_args.kwargs["fallback_voice"], "v2")

        with patch.object(
            tts_wrapper,
            "synthesize_text",
            return_value=adapter.TTSResult(audio_bytes=b"RIFF", duration_seconds=0.5),
        ) as mock_chunk_synth:
            chunks = tts_wrapper.synthesize_text_chunks(
                "Bản tin công nghệ.",
                voice="v1",
                rate="-5%",
                volume="+10%",
                max_chars=200,
                fallback_voice="v2",
            )
            self.assertEqual(chunks, [])
            self.assertEqual(mock_chunk_synth.call_args.kwargs["volume"], "+10%")
            self.assertEqual(mock_chunk_synth.call_args.kwargs["max_chunk_chars"], 200)
            self.assertEqual(mock_chunk_synth.call_args.kwargs["fallback_voice"], "v2")

    def test_load_piper_voice_downloads_hf_repo_when_missing(self):
        import tempfile
        from pathlib import Path
        import huggingface_hub
        import piper

        adapter._load_piper_voice.cache_clear()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                src_dir = tmp_dir / "hf_cache"
                src_dir.mkdir(parents=True, exist_ok=True)
                downloaded_files: list[tuple[str, str]] = []

                def fake_hf_download(*, repo_id: str, filename: str):
                    downloaded_files.append((repo_id, filename))
                    f = src_dir / filename
                    f.write_text("stub", encoding="utf-8")
                    return str(f)

                sentinel_voice = object()
                model_dir = tmp_dir / "piper_models"
                with patch.object(adapter, "PIPER_DIR", model_dir), patch.object(
                    huggingface_hub, "hf_hub_download", side_effect=fake_hf_download
                ), patch.object(
                    piper.PiperVoice, "load", return_value=sentinel_voice
                ) as mock_load:
                    loaded = adapter._load_piper_voice(adapter.DEFAULT_VOICE)

                self.assertIs(loaded, sentinel_voice)
                self.assertEqual(
                    downloaded_files,
                    [
                        (
                            "CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39",
                            "vi_VN-csa-voice-piper-v3-medium.onnx",
                        ),
                        (
                            "CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39",
                            "vi_VN-csa-voice-piper-v3-medium.onnx.json",
                        ),
                    ],
                )
                self.assertTrue((model_dir / "vi_VN-csa-voice-piper-v3-medium.onnx").is_file())
                self.assertTrue((model_dir / "vi_VN-csa-voice-piper-v3-medium.onnx.json").is_file())
                mock_load.assert_called_once()
        finally:
            adapter._load_piper_voice.cache_clear()

    def test_concatenate_wav_bytes_produces_valid_combined_wav(self):
        part1 = _make_wav_bytes(0.25, framerate=22050)
        part2 = _make_wav_bytes(0.35, framerate=22050)
        combined = adapter._concatenate_wav_bytes([part1, part2])

        with wave.open(io.BytesIO(combined), "rb") as reader:
            self.assertEqual(reader.getnchannels(), 1)
            self.assertEqual(reader.getsampwidth(), 2)
            self.assertEqual(reader.getframerate(), 22050)
            self.assertAlmostEqual(
                reader.getnframes() / reader.getframerate(),
                0.60,
                places=2,
            )

        # Cross-sample-rate merge (e.g. 22050 Hz primary + 16000 Hz fallback)
        part_16k = _make_wav_bytes(0.20, framerate=16000)
        mixed = adapter._concatenate_wav_bytes([part1, part_16k])
        with wave.open(io.BytesIO(mixed), "rb") as reader:
            self.assertEqual(reader.getframerate(), 22050)
            self.assertAlmostEqual(reader.getnframes() / reader.getframerate(), 0.45, places=2)

    def test_cancel_event_stops_remaining_chunks(self):
        calls: list[str] = []
        cancel_event = threading.Event()
        sample_wav = _make_wav_bytes(0.3)

        def fake_synth(text, voice, rate, volume):
            calls.append(text)
            return sample_wav, 0.3

        def on_segment(_audio_bytes, _meta):
            cancel_event.set()

        long_text = (
            "Đây là câu thứ nhất khá dài để tách thành phân đoạn mở đầu giúp trình duyệt bắt đầu phát âm thanh nhanh nhất có thể ngay lập tức. "
            "Đây là câu thứ hai dài hơn nữa và sẽ bị hủy bỏ ngay khi người dùng gửi câu hỏi mới trong lúc đang nghe."
        )
        with patch.object(adapter, "_synthesize_wav_sync", side_effect=fake_synth):
            result = asyncio.run(
                adapter.synthesize_text(
                    long_text,
                    segment_callback=on_segment,
                    cancel_event=cancel_event,
                )
            )

        self.assertEqual(len(calls), 1)
        self.assertEqual(len(result.failed_segments), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
