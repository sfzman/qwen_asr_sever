import threading
import time
from pathlib import Path

from app.asr_service import QwenASRService, join_transcripts, map_language_hint
from app.config import RuntimeConfig


class DummyModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, language=None, **kwargs):
        self.calls.append((audio, language, kwargs))
        text = Path(audio).stem
        return [{"text": text, "language": language or "auto"}]


def test_map_language_hint_supports_short_codes():
    assert map_language_hint("zh") == "Chinese"
    assert map_language_hint("en") == "English"
    assert map_language_hint(None) is None


def test_join_transcripts_preserves_order():
    assert join_transcripts(["hello", "world"]) == "hello world"


def test_transcribe_chunks_calls_model_in_order(tmp_path):
    model = DummyModel()
    service = QwenASRService(
        model_name="Qwen/Qwen3-ASR-0.6B",
        runtime=RuntimeConfig(device="cpu", dtype="fp32"),
    )
    service._model = model

    first = tmp_path / "part1.wav"
    second = tmp_path / "part2.wav"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    result = service.transcribe_chunks([first, second], language="zh")

    assert result["text"] == "part1 part2"
    assert result["language"] == "Chinese"
    assert model.calls[0][1] == "Chinese"
    assert model.calls[1][1] == "Chinese"


def test_load_model_only_initializes_once_under_race():
    calls = 0

    def factory():
        nonlocal calls
        time.sleep(0.05)
        calls += 1
        return DummyModel()

    service = QwenASRService(
        model_name="Qwen/Qwen3-ASR-0.6B",
        runtime=RuntimeConfig(device="cpu", dtype="fp32"),
        model_factory=factory,
    )

    threads = [threading.Thread(target=service.load_model) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert calls == 1
