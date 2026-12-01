"""Unit tests for the hands-free voice activity detector."""

from __future__ import annotations

import unittest

import numpy as np

from config import VOICE_END_SILENCE_SECONDS, VOICE_SAMPLE_RATE
from voice.vad import HandsFreeVAD

FRAME_SAMPLES = int(VOICE_SAMPLE_RATE * 0.02)  # 20ms WebRTC frame = 320 samples


def _make_frame(target_rms: float, samples: int = FRAME_SAMPLES) -> np.ndarray:
    """Create one deterministic mono int16 400 Hz frame with the requested RMS."""
    if target_rms <= 0:
        return np.zeros(samples, dtype=np.int16)
    t = np.arange(samples, dtype=np.float32) / float(VOICE_SAMPLE_RATE)
    amplitude = float(target_rms) * np.sqrt(2.0)
    return np.round(amplitude * np.sin(2.0 * np.pi * 400.0 * t)).astype(np.int16)


def _feed_duration(
    vad: HandsFreeVAD,
    seconds: float,
    target_rms: float,
) -> list[np.ndarray]:
    """Feed ``seconds`` of constant-RMS 20ms frames and collect emitted utterances."""
    frame = _make_frame(target_rms)
    num_frames = int(round(seconds / 0.02))
    emitted: list[np.ndarray] = []
    for _ in range(num_frames):
        pcm = vad.process_frame(frame)
        if pcm is not None:
            emitted.append(pcm)
    return emitted


class HandsFreeVADTests(unittest.TestCase):
    def test_mid_sentence_pause_does_not_split_utterance(self):
        vad = HandsFreeVAD()
        self.assertGreaterEqual(vad.end_silence_seconds, 1.5)
        self.assertEqual(vad.end_silence_seconds, VOICE_END_SILENCE_SECONDS)

        emitted: list[np.ndarray] = []
        emitted.extend(_feed_duration(vad, 0.4, 120.0))   # ambient
        emitted.extend(_feed_duration(vad, 0.8, 2000.0))  # clause 1 ("Hello em iu")
        emitted.extend(_feed_duration(vad, 0.5, 120.0))   # ~0.5s mid-sentence pause
        self.assertEqual(emitted, [], "0.5s comma pause should not split the sentence")
        self.assertTrue(vad.is_speaking)

        emitted.extend(_feed_duration(vad, 1.5, 1800.0))  # clause 2 ("tìm cho anh...")
        self.assertEqual(emitted, [])

        emitted.extend(_feed_duration(vad, 1.7, 120.0))   # end-of-utterance silence
        self.assertEqual(len(emitted), 1)

        duration_s = emitted[0].size / VOICE_SAMPLE_RATE
        # Covers pre-roll + clause 1 + 0.5s pause + clause 2 + 0.25s trailing keep (~3.29s),
        # while trimming >1.3s of excess trailing silence relative to 4.64s untrimmed.
        self.assertGreater(duration_s, 2.3)
        self.assertLess(duration_s, 3.45)

    def test_one_second_pause_kept_within_default_gap(self):
        vad = HandsFreeVAD()
        emitted: list[np.ndarray] = []
        emitted.extend(_feed_duration(vad, 0.4, 120.0))
        emitted.extend(_feed_duration(vad, 0.8, 2000.0))
        emitted.extend(_feed_duration(vad, 1.0, 120.0))
        self.assertEqual(emitted, [], "1.0s pause should remain open under 1.6s gap")
        self.assertTrue(vad.is_speaking)

        emitted.extend(_feed_duration(vad, 1.2, 1800.0))
        emitted.extend(_feed_duration(vad, 1.8, 120.0))
        self.assertEqual(len(emitted), 1)
        self.assertGreater(emitted[0].size / VOICE_SAMPLE_RATE, 3.0)

    def test_noise_floor_does_not_explode_during_speech(self):
        vad = HandsFreeVAD()
        _feed_duration(vad, 0.4, 120.0)
        _feed_duration(vad, 2.0, 3000.0)
        self.assertLess(vad.noise_floor, 300.0)
        self.assertLess(vad.start_threshold, 800.0)

    def test_hysteresis_keeps_soft_continuation_active(self):
        vad = HandsFreeVAD()
        self.assertLess(vad.continue_threshold, vad.start_threshold)

        # Loud onset followed by soft continuation between continue_threshold (~320)
        # and start_threshold (450).
        emitted = _feed_duration(vad, 0.1, 2000.0)
        emitted.extend(_feed_duration(vad, 1.2, 360.0))
        self.assertEqual(emitted, [])
        self.assertTrue(vad.is_speaking)
        self.assertEqual(vad.silence_seconds, 0.0)

    def test_custom_end_silence_seconds_respected(self):
        vad = HandsFreeVAD(end_silence_seconds=2.4)
        emitted: list[np.ndarray] = []
        emitted.extend(_feed_duration(vad, 0.4, 120.0))
        emitted.extend(_feed_duration(vad, 0.8, 2000.0))
        emitted.extend(_feed_duration(vad, 1.8, 120.0))
        self.assertEqual(emitted, [], "1.8s pause must not end when configured to 2.4s")
        self.assertTrue(vad.is_speaking)

        emitted.extend(_feed_duration(vad, 0.8, 120.0))
        self.assertEqual(len(emitted), 1)

    def test_short_impulse_ignored(self):
        vad = HandsFreeVAD()
        emitted: list[np.ndarray] = []
        emitted.extend(_feed_duration(vad, 0.4, 120.0))
        emitted.extend(_feed_duration(vad, 0.1, 3000.0))
        emitted.extend(_feed_duration(vad, 2.0, 120.0))
        self.assertEqual(emitted, [])

    def test_steady_flat_noise_adapts_and_drops_while_dynamic_long_speech_returns(self):
        # 1) Constant steady noise above start_threshold should adapt noise_floor and drop.
        flat_vad = HandsFreeVAD()
        flat_emitted = _feed_duration(flat_vad, 21.0, 900.0)
        self.assertEqual(flat_emitted, [])
        self.assertGreaterEqual(flat_vad.noise_floor, 800.0)

        # 2) Long dynamic speech alternating 900 RMS and 2800 RMS must return audio.
        speech_vad = HandsFreeVAD()
        soft_frame = _make_frame(900.0)
        loud_frame = _make_frame(2800.0)
        dynamic_emitted: list[np.ndarray] = []
        for idx in range(int(round(21.0 / 0.02))):
            frame = soft_frame if (idx // 5) % 2 == 0 else loud_frame
            pcm = speech_vad.process_frame(frame)
            if pcm is not None:
                dynamic_emitted.append(pcm)
        self.assertGreaterEqual(len(dynamic_emitted), 1)
        self.assertGreaterEqual(dynamic_emitted[0].size / VOICE_SAMPLE_RATE, 19.9)


if __name__ == "__main__":
    unittest.main()
