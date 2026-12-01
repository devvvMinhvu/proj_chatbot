"""Voice activity detection state machine for hands-free Vietnamese voice input."""

from __future__ import annotations

import numpy as np

from config import (
    VOICE_END_SILENCE_SECONDS,
    VOICE_MAX_UTTERANCE_SECONDS,
    VOICE_MIN_SPEECH_SECONDS,
    VOICE_PRE_ROLL_FRAMES,
    VOICE_SAMPLE_RATE,
    VOICE_TRAILING_SILENCE_KEEP_SECONDS,
    VOICE_VAD_RMS_THRESHOLD,
)


class HandsFreeVAD:
    """Adaptive frame-by-frame VAD with start/continue hysteresis and silence trim."""

    def __init__(
        self,
        *,
        sample_rate: int = VOICE_SAMPLE_RATE,
        vad_rms_threshold: float = VOICE_VAD_RMS_THRESHOLD,
        end_silence_seconds: float = VOICE_END_SILENCE_SECONDS,
        min_speech_seconds: float = VOICE_MIN_SPEECH_SECONDS,
        max_utterance_seconds: float = VOICE_MAX_UTTERANCE_SECONDS,
        pre_roll_frames: int = VOICE_PRE_ROLL_FRAMES,
        trailing_silence_keep_seconds: float = VOICE_TRAILING_SILENCE_KEEP_SECONDS,
        default_noise_floor: float = 150.0,
        min_noise_floor: float = 60.0,
        max_noise_floor: float = 2500.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.vad_rms_threshold = float(vad_rms_threshold)
        self.end_silence_seconds = float(end_silence_seconds)
        self.min_speech_seconds = float(min_speech_seconds)
        self.max_utterance_seconds = float(max_utterance_seconds)
        self.pre_roll_frames = int(pre_roll_frames)
        self.trailing_silence_keep_seconds = float(trailing_silence_keep_seconds)
        self.default_noise_floor = float(default_noise_floor)
        self.min_noise_floor = float(min_noise_floor)
        self.max_noise_floor = float(max_noise_floor)

        self.noise_floor: float = float(default_noise_floor)
        self.is_speaking: bool = False
        self.chunks: list[np.ndarray] = []
        self.pre_roll: list[np.ndarray] = []
        self.silence_seconds: float = 0.0
        self.speech_seconds: float = 0.0
        self.total_seconds: float = 0.0
        self.min_utterance_rms: float = float("inf")
        self.max_utterance_rms: float = 0.0

    @property
    def start_threshold(self) -> float:
        """RMS threshold required to begin a new speech utterance."""
        return max(float(self.vad_rms_threshold), self.noise_floor * 2.2 + 120.0)

    @property
    def continue_threshold(self) -> float:
        """Lower hysteresis RMS threshold to sustain an active speech utterance."""
        return min(
            self.start_threshold,
            max(float(self.vad_rms_threshold) * 0.7, self.noise_floor * 1.6 + 80.0),
        )

    def reset_buffer(self) -> None:
        """Clear utterance buffers and timers while preserving the calibrated noise floor."""
        self.chunks = []
        self.pre_roll = []
        self.is_speaking = False
        self.silence_seconds = 0.0
        self.speech_seconds = 0.0
        self.total_seconds = 0.0
        self.min_utterance_rms = float("inf")
        self.max_utterance_rms = 0.0

    def process_frame(self, samples: np.ndarray) -> np.ndarray | None:
        """Consume one mono int16 PCM frame and return a complete utterance PCM array when ended."""
        samples = np.asarray(samples, dtype=np.int16).reshape(-1)
        if samples.size == 0 or self.sample_rate <= 0:
            return None

        frame_seconds = samples.size / self.sample_rate
        rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
        start_thr = self.start_threshold
        cont_thr = self.continue_threshold

        if not self.is_speaking:
            if rms < self.noise_floor:
                nf = 0.85 * self.noise_floor + 0.15 * rms
            elif rms < start_thr:
                nf = 0.92 * self.noise_floor + 0.08 * rms
            else:
                nf = self.noise_floor
            self.noise_floor = min(self.max_noise_floor, max(self.min_noise_floor, nf))

            if rms < start_thr:
                if self.pre_roll_frames > 0:
                    self.pre_roll.append(samples.copy())
                    if len(self.pre_roll) > self.pre_roll_frames:
                        self.pre_roll.pop(0)
                return None

            pre_roll = self.pre_roll
            self.is_speaking = True
            self.chunks = list(pre_roll) + [samples.copy()]
            self.total_seconds = (
                sum(len(part) for part in pre_roll) / self.sample_rate + frame_seconds
            )
            self.speech_seconds = frame_seconds
            self.silence_seconds = 0.0
            self.min_utterance_rms = rms
            self.max_utterance_rms = rms
            self.pre_roll = []
            return None

        self.min_utterance_rms = min(self.min_utterance_rms, rms)
        self.max_utterance_rms = max(self.max_utterance_rms, rms)
        self.chunks.append(samples.copy())
        self.total_seconds += frame_seconds

        if rms >= cont_thr:
            self.speech_seconds += frame_seconds
            self.silence_seconds = 0.0
        else:
            self.silence_seconds += frame_seconds
            adapted = 0.95 * self.noise_floor + 0.05 * rms
            self.noise_floor = min(self.max_noise_floor, max(self.min_noise_floor, adapted))

        ended_by_silence = self.silence_seconds >= self.end_silence_seconds
        ended_by_max_len = self.total_seconds >= self.max_utterance_seconds
        if not (ended_by_silence or ended_by_max_len):
            return None

        speech_seconds = self.speech_seconds
        silence_seconds = self.silence_seconds
        chunks = self.chunks
        min_rms = self.min_utterance_rms
        max_rms = self.max_utterance_rms
        self.reset_buffer()

        # Steady flat background noise above cont_thr should recalibrate the floor and drop.
        if ended_by_max_len and min_rms >= cont_thr and max_rms <= min_rms * 1.5:
            self.noise_floor = min(self.max_noise_floor, max(self.noise_floor, min_rms))
            return None

        if speech_seconds < self.min_speech_seconds or not chunks:
            return None

        pcm = np.concatenate(chunks)
        if ended_by_silence and silence_seconds > self.trailing_silence_keep_seconds:
            trim_samples = int(
                (silence_seconds - self.trailing_silence_keep_seconds) * self.sample_rate
            )
            max_trim = max(0, pcm.size - int(self.min_speech_seconds * self.sample_rate))
            trim_samples = min(trim_samples, max_trim)
            if trim_samples > 0:
                pcm = pcm[:-trim_samples]
        return pcm
