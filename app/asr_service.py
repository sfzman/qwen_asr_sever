from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Any

from app.config import RuntimeConfig


LANGUAGE_HINTS = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
}


def map_language_hint(language: str | None) -> str | None:
    if language is None:
        return None
    return LANGUAGE_HINTS.get(language.lower(), language)


def join_transcripts(chunks: list[str]) -> str:
    return " ".join(chunk.strip() for chunk in chunks if chunk.strip())


class QwenASRService:
    def __init__(
        self,
        model_name: str,
        runtime: RuntimeConfig,
        max_new_tokens: int = 4096,
        model_factory=None,
    ) -> None:
        self.model_name = model_name
        self.runtime = runtime
        self.max_new_tokens = max_new_tokens
        self._model_factory = model_factory
        self._model = None
        self._load_lock = Lock()
        self.model_loaded = False
        self.load_error: str | None = None

    def load_model(self):
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is not None:
                return self._model

            try:
                if self._model_factory is not None:
                    model = self._model_factory()
                else:
                    from qwen_asr import Qwen3ASRModel

                    device_map = {
                        "cuda": "cuda:0",
                        "mps": "mps",
                        "cpu": "cpu",
                    }[self.runtime.device]
                    model = Qwen3ASRModel.from_pretrained(
                        self.model_name,
                        dtype=self.runtime.dtype,
                        device_map=device_map,
                        max_inference_batch_size=1,
                        max_new_tokens=self.max_new_tokens,
                    )
                self._model = model
                self.model_loaded = True
                self.load_error = None
                return model
            except Exception as exc:  # pragma: no cover - exercised in runtime only
                self.load_error = str(exc)
                self.model_loaded = False
                raise

    def health(self) -> dict[str, Any]:
        return {
            "status": "healthy" if self.load_error is None else "degraded",
            "model_loaded": self.model_loaded,
            "model": self.model_name,
            "device": self.runtime.device,
            "load_error": self.load_error,
        }

    def transcribe_path(self, path: Path, language: str | None) -> dict[str, str | None]:
        hint = map_language_hint(language)
        results = self.load_model().transcribe(
            audio=str(path),
            language=hint,
        )
        first = results[0]
        text = getattr(first, "text", None)
        if text is None and isinstance(first, dict):
            text = first.get("text")
        detected_language = getattr(first, "language", None)
        if detected_language is None and isinstance(first, dict):
            detected_language = first.get("language")
        return {
            "text": (text or "").strip(),
            "language": detected_language or hint,
        }

    def transcribe_chunks(self, paths: list[Path], language: str | None) -> dict[str, str | None]:
        transcripts: list[str] = []
        detected_language: str | None = map_language_hint(language)
        chunk_results: list[dict[str, str | None]] = []
        for path in paths:
            result = self.transcribe_path(path, language)
            transcripts.append(result["text"] or "")
            detected_language = result["language"] or detected_language
            chunk_results.append(
                {
                    "path": str(path),
                    "text": result["text"],
                    "language": result["language"],
                }
            )
        return {
            "language": detected_language,
            "text": join_transcripts(transcripts),
            "chunks": chunk_results,
        }
