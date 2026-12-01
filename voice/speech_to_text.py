"""Vietnamese speech transcription helpers using SpeechRecognition."""
from __future__ import annotations

from io import BytesIO
import wave

import numpy as np


class SpeechRecognitionError(RuntimeError):
    """Raised when audio cannot be transcribed."""


SpeechToTextError = SpeechRecognitionError


def _to_bytes(audio) -> bytes:
    if isinstance(audio, (bytes, bytearray)):
        data = bytes(audio)
    elif hasattr(audio, "getvalue"):
        data = audio.getvalue()
    elif hasattr(audio, "read"):
        try:
            audio.seek(0)
        except (AttributeError, OSError):
            pass
        data = audio.read()
    else:
        raise TypeError("audio phải là bytes hoặc đối tượng file-like.")

    if not data:
        raise SpeechRecognitionError("Không nhận được dữ liệu âm thanh.")
    return bytes(data)


def pcm_to_wav(pcm: np.ndarray, sample_rate: int) -> bytes:
    """Wrap mono int16 PCM samples as a standard WAV file."""
    pcm = np.asarray(pcm, dtype="<i2").reshape(-1)
    if pcm.size == 0 or sample_rate <= 0:
        raise SpeechRecognitionError("Đoạn ghi âm rỗng hoặc sai định dạng.")
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


def transcribe_audio(
    audio: bytes | bytearray,
    language: str = "vi-VN",
    operation_timeout: int = 20,
) -> str:
    """Transcribe one WAV utterance recorded by the browser."""
    try:
        import speech_recognition as sr
    except ImportError as exc:
        raise SpeechRecognitionError(
            "Thiếu SpeechRecognition. Chạy: "
            "python -m pip install SpeechRecognition"
        ) from exc

    audio_bytes = _to_bytes(audio)
    recognizer = sr.Recognizer()
    recognizer.operation_timeout = operation_timeout

    try:
        with sr.AudioFile(BytesIO(audio_bytes)) as audio_file:
            audio_data = recognizer.record(audio_file)
    except (ValueError, OSError) as exc:
        raise SpeechRecognitionError(
            "Dữ liệu micro không phải WAV hợp lệ. Hãy kiểm tra micro và thử lại."
        ) from exc

    try:
        text = recognizer.recognize_google(audio_data, language=language)
    except sr.UnknownValueError as exc:
        raise SpeechRecognitionError(
            "Chưa nghe rõ câu nói. Hãy nói gần micro hơn hoặc giảm tiếng ồn."
        ) from exc
    except sr.RequestError as exc:
        raise SpeechRecognitionError(
            "Không kết nối được dịch vụ nhận dạng Google. Hãy kiểm tra Internet."
        ) from exc

    text = (text or "").strip()
    if not text:
        raise SpeechRecognitionError("Không nhận diện được nội dung giọng nói.")
    return text


transcribe_wav = transcribe_audio
