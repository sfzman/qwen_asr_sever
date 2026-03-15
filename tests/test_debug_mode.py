import asyncio
import json
from pathlib import Path

from app.api import process_task
from app.config import AppSettings
from app.media import PreparedMedia
from app.queue_manager import TaskQueue
from app.storage import StorageManager


class FakeMediaProcessor:
    def prepare_chunks(self, source_path: Path, media_type: str, work_dir: Path) -> PreparedMedia:
        work_dir.mkdir(parents=True, exist_ok=True)
        extracted = work_dir / "extracted.wav"
        normalized = work_dir / "normalized.wav"
        chunks_dir = work_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        chunk_path = chunks_dir / "chunk_001.wav"

        extracted.write_bytes(b"video-audio")
        normalized.write_bytes(b"normalized")
        chunk_path.write_bytes(b"chunk")

        return PreparedMedia(
            source_path=source_path,
            media_type=media_type,
            duration=42.0,
            silence_ranges=[(10.0, 11.0)],
            chunk_plan=[(0.0, 42.0)],
            extracted_audio_path=extracted,
            normalized_audio_path=normalized,
            chunk_paths=[chunk_path],
        )


class FakeASRService:
    def transcribe_chunks(self, paths, language):
        return {
            "language": "Chinese",
            "text": "debug transcript",
            "chunks": [
                {
                    "path": str(paths[0]),
                    "text": "debug transcript",
                    "language": "Chinese",
                }
            ],
        }


def test_process_task_keeps_intermediate_artifacts_and_debug_manifest(tmp_path: Path):
    settings = AppSettings(data_root=tmp_path / "data", debug=True)
    storage = StorageManager(
        uploads_dir=settings.uploads_dir,
        work_dir=settings.work_dir,
        results_dir=settings.results_dir,
    )
    queue = TaskQueue(max_size=10)
    source_path = storage.write_upload("task1234", "clip.mp4", b"video")
    queue.submit(source_path=source_path, language="zh", media_type="video", task_id="task1234")
    record = queue.pop_next()
    assert record is not None

    asyncio.run(
        process_task(
            record=record,
            settings=settings,
            storage=storage,
            media=FakeMediaProcessor(),
            asr=FakeASRService(),
            queue=queue,
        )
    )

    result = storage.load_result("task1234")
    assert result["status"] == "completed"
    assert result["debug_dir"] == str(settings.work_dir / "task1234")

    debug_path = settings.work_dir / "task1234" / "debug.json"
    assert debug_path.exists()
    debug_payload = json.loads(debug_path.read_text(encoding="utf-8"))
    assert debug_payload["phase"] == "completed"
    assert debug_payload["normalized_audio_path"].endswith("normalized.wav")
    assert debug_payload["chunk_paths"][0].endswith("chunk_001.wav")
    assert debug_payload["chunk_results"][0]["text"] == "debug transcript"

    assert (settings.work_dir / "task1234" / "extracted.wav").exists()
    assert (settings.work_dir / "task1234" / "normalized.wav").exists()
    assert (settings.work_dir / "task1234" / "chunks" / "chunk_001.wav").exists()
