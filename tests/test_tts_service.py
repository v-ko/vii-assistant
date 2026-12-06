"""Tests for Kokoro ONNX TTS phonemization, chunking, /tts endpoint, and client synthesizer."""

from __future__ import annotations

import base64
import io
import shutil
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from assistant.agents.voice_replies import InferenceServerTtsSynthesizer
from assistant.inference.server import app as inference_app
from assistant.inference.tts_service import (
    KOKORO_SAMPLE_RATE,
    KokoroOnnxTtsBackend,
    TtsResult,
    TtsService,
    TtsWordTiming,
    espeak_ipa_to_kokoro,
    estimate_chunk_word_timings,
    phonemize_for_kokoro,
    split_text_chunks,
)


def test_phonemize_and_chunk_timings_preserve_punctuation_and_offsets() -> None:
    # 1. IPA mapping converts espeak tie diphthongs and strips raw tie chars
    assert espeak_ipa_to_kokoro("pˈa^ɪθən rˈɛdi", lang_code="a") == "pˈIθən ɹˈɛdi"

    # 2. Sentence splitting preserves decimals like `3.14`
    chunks = split_text_chunks("Python 3.14 works! Ready to ship.")
    assert chunks == ["Python 3.14 works!", "Ready to ship."]

    # 3. Cumulative word timings stay monotonic across multi-sentence chunks
    w1 = estimate_chunk_word_timings("Hello, world!", offset_ms=0, duration_ms=500)
    w2 = estimate_chunk_word_timings("Ready.", offset_ms=500, duration_ms=250)
    assert [w.word for w in w1 + w2] == ["Hello", "world", "Ready"]
    assert w1[0].start_ms == 0
    assert w1[-1].end_ms == 500
    assert w2[0].start_ms == 500
    assert w2[-1].end_ms == 750

    # 4. Real espeak-ng phonemization preserves comma/period without splitting `3.14`
    if shutil.which("espeak-ng"):
        ps = phonemize_for_kokoro("All green, on Python 3.14.", lang_code="a")
        assert "," in ps and ps.endswith(".")
        assert "^" not in ps


class _FakeOrtSession:
    def __init__(self) -> None:
        self.calls: list[dict[str, np.ndarray]] = []

    def run(self, _outputs, inputs: dict[str, np.ndarray]):
        self.calls.append(inputs)
        # Emit 0.5s (12000 samples) per chunk
        return (np.full((1, 12000), 0.25, dtype=np.float32),)


def test_kokoro_onnx_backend_multi_sentence_synthesis(tmp_path) -> None:
    if not shutil.which("espeak-ng"):
        pytest.skip("espeak-ng not installed")

    # Populate a fake local model dir with a real voice vector + minimal vocab
    voice_dir = tmp_path / "voices"
    voice_dir.mkdir()
    np.zeros((510, 1, 256), dtype=np.float32).tofile(voice_dir / "af_heart.bin")

    backend = KokoroOnnxTtsBackend(model_dir=tmp_path)
    fake_sess = _FakeOrtSession()
    backend._session = fake_sess
    backend._vocab = {
        ch: i + 1
        for i, ch in enumerate(" ,.!?ˈˌaæɑɔəɛɪiʊuʌbdefɡhklmnŋprstvwzɹʃʒʤʧAIWOYQθð")
    }

    result = backend.synthesize("Hello, world! Ready now.", voice="af_heart", speed=1.0)
    assert result.sample_rate == KOKORO_SAMPLE_RATE
    assert result.duration_ms == 1000  # 2 chunks x 500ms
    assert len(result.pcm16) == 24000 * 2
    assert len(fake_sess.calls) == 2
    assert [w.word for w in result.words] == ["Hello", "world", "Ready", "now"]
    assert result.words[2].start_ms == 500
    assert result.words[-1].end_ms == 1000


class _FakeTtsBackend:
    def synthesize(
        self,
        text: str,
        *,
        voice: str = "af_heart",
        speed: float = 1.0,
        lang_code: str = "a",
    ) -> TtsResult:
        del voice, speed, lang_code
        pcm = (np.zeros(2400, dtype="<i2")).tobytes()
        return TtsResult(
            pcm16=pcm,
            sample_rate=24000,
            duration_ms=100,
            words=[TtsWordTiming(word=text.split()[0], start_ms=0, end_ms=90)],
        )


@pytest.mark.asyncio
async def test_tts_http_endpoint_and_synthesizer_adapter() -> None:
    inference_app.state.tts_service = TtsService(backend=_FakeTtsBackend())
    client = TestClient(inference_app)

    # 1. Valid request returns base64 PCM16 + word timings
    resp = client.post("/tts", json={"text": "Done refactoring.", "voice": "af_heart"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert body["sample_rate"] == 24000
    assert body["duration_ms"] == 100
    assert body["words"] == [{"word": "Done", "start_ms": 0, "end_ms": 90}]
    assert len(base64.b64decode(body["audio_pcm16_b64"])) == 4800

    # 2. Validation errors (blank text, path-like voice IDs, bad lang_code) return HTTP 400
    bad = client.post("/tts", json={"text": "   "})
    assert bad.status_code == 400
    assert bad.json()["status"] == "error"

    path_voice = client.post("/tts", json={"text": "Hi", "voice": "/tmp/evil.pt"})
    assert path_voice.status_code == 400
    assert path_voice.json()["status"] == "error"

    bad_lang = client.post("/tts", json={"text": "Hi", "lang_code": "invalid"})
    assert bad_lang.status_code == 400
    assert bad_lang.json()["status"] == "error"

    # 3. InferenceServerTtsSynthesizer wraps server payload into a valid WAV
    class _StubClient:
        async def synthesize_speech(
            self, text: str, *, voice: str = "af_heart"
        ) -> dict:
            return client.post("/tts", json={"text": text, "voice": voice}).json()

    synthesizer = InferenceServerTtsSynthesizer(_StubClient())
    synth = await synthesizer.synthesize("Done refactoring.")
    assert synth.mime == "audio/wav"
    assert synth.duration_ms == 100
    assert synth.words[0].word == "Done"
    with wave.open(io.BytesIO(synth.audio_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 2400
