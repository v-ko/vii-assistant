"""Tests for Kokoro ONNX TTS phonemization, chunking, /tts endpoint, and client synthesizer."""

from __future__ import annotations

import base64
import io
import json
import shutil
import struct
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from assistant.agents.voice_replies import InferenceServerTtsSynthesizer
from assistant.inference.pocket_tts import (
    parse_voices_bin,
    split_pocket_text_chunks,
)
from assistant.inference.server import app as inference_app
from assistant.inference.tts_service import (
    KOKORO_SAMPLE_RATE,
    KokoroOnnxTtsBackend,
    TtsChunk,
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


class _FakeStreamingBackend:
    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str = "alba",
        speed: float = 1.0,
        lang_code: str = "a",
    ):
        del voice, speed, lang_code
        parts = [p.strip() for p in text.split(".") if p.strip()]
        offset_ms = 0
        for idx, part in enumerate(parts):
            pcm = np.full(2400, 100 * (idx + 1), dtype="<i2").tobytes()
            words = [
                TtsWordTiming(
                    word=part.split()[0], start_ms=offset_ms, end_ms=offset_ms + 90
                )
            ]
            yield TtsChunk(
                index=idx,
                text=part,
                pcm16=pcm,
                sample_rate=24000,
                duration_ms=100,
                offset_ms=offset_ms,
                words=words,
            )
            offset_ms += 100

    def synthesize(
        self,
        text: str,
        *,
        voice: str = "alba",
        speed: float = 1.0,
        lang_code: str = "a",
    ) -> TtsResult:
        chunks = list(
            self.synthesize_stream(text, voice=voice, speed=speed, lang_code=lang_code)
        )
        return TtsResult(
            pcm16=b"".join(c.pcm16 for c in chunks),
            sample_rate=24000,
            duration_ms=sum(c.duration_ms for c in chunks),
            words=[w for c in chunks for w in c.words],
        )


def test_pocket_chunking_voices_bin_and_ndjson_stream() -> None:
    # 1. Fast-start clause splitting breaks a long opening sentence on a natural comma
    long_first = (
        "After reviewing all the benchmarks on CPU today, "
        "Pocket TTS starts speaking fast while staying lightweight. Second sentence."
    )
    chunks = split_pocket_text_chunks(long_first, max_tokens=50)
    assert len(chunks) == 3
    assert chunks[0].endswith(",")
    assert chunks[2] == "Second sentence."

    # 2. PTVB1 binary voice archive parses float32 and int64 tensors accurately
    buf = bytearray(b"PTVB1")
    buf += struct.pack("<I", 1)  # 1 voice
    buf += struct.pack("<H", 4) + b"alba"
    buf += struct.pack("<H", 2)  # 2 tensors
    k1 = b"layer0/cache"
    arr1 = np.array([[1.5, -2.0]], dtype=np.float32)
    buf += struct.pack("<H", len(k1)) + k1
    buf += struct.pack("<BBII", 0, 2, 1, 2)
    buf += struct.pack("<I", arr1.nbytes) + arr1.tobytes()
    k2 = b"layer0/offset"
    arr2 = np.array([126], dtype=np.int64)
    buf += struct.pack("<H", len(k2)) + k2
    buf += struct.pack("<BBI", 1, 1, 1)
    buf += struct.pack("<I", arr2.nbytes) + arr2.tobytes()

    parsed = parse_voices_bin(bytes(buf))
    assert np.allclose(parsed["alba"]["layer0"]["cache"], arr1)
    assert int(parsed["alba"]["layer0"]["offset"][0]) == 126

    # 3. POST /tts/stream yields ordered NDJSON chunks with monotonic offsets and done summary
    inference_app.state.tts_service = TtsService(backend=_FakeStreamingBackend())
    client = TestClient(inference_app)

    resp = client.post(
        "/tts/stream", json={"text": "First chunk. Second chunk.", "voice": "alba"}
    )
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    assert [e["type"] for e in events] == ["chunk", "chunk", "done"]
    assert events[0]["index"] == 0 and events[0]["offset_ms"] == 0
    assert events[1]["index"] == 1 and events[1]["offset_ms"] == 100
    assert events[1]["words"][0]["start_ms"] == 100
    assert events[2]["chunk_count"] == 2 and events[2]["duration_ms"] == 200

    # 4. Invalid params fail with HTTP 400 before starting a stream
    bad = client.post("/tts/stream", json={"text": "Hi", "voice": "../escape"})
    assert bad.status_code == 400
