from io import BytesIO
from pathlib import Path

import pytest

from app.queue_manager import QueueFullError, TaskQueue
from app.storage import ResultStore, StorageManager


def test_queue_rejects_when_full(tmp_path: Path):
    queue = TaskQueue(max_size=1)
    first = queue.submit(tmp_path / "a.wav", language=None, media_type="audio")
    assert first.status == "pending"

    with pytest.raises(QueueFullError):
        queue.submit(tmp_path / "b.wav", language=None, media_type="audio")


def test_result_store_persists_payload(tmp_path: Path):
    store = ResultStore(results_dir=tmp_path)
    payload = {
        "task_id": "abc",
        "status": "completed",
        "language": "zh",
        "text": "hello",
        "timestamp": "2026-03-15T12:15:00",
    }
    store.save(payload)
    assert (tmp_path / "abc.json").exists()
    assert store.load("abc") == payload


def test_queue_counts_processing_toward_capacity(tmp_path: Path):
    queue = TaskQueue(max_size=1)
    first = queue.submit(tmp_path / "a.wav", language=None, media_type="audio")
    assert first.status == "pending"
    queue.pop_next()

    with pytest.raises(QueueFullError):
        queue.submit(tmp_path / "b.wav", language=None, media_type="audio")


def test_storage_sanitizes_filename_and_writes_stream(tmp_path: Path):
    storage = StorageManager(
        uploads_dir=tmp_path / "uploads",
        work_dir=tmp_path / "work",
        results_dir=tmp_path / "results",
    )
    source = BytesIO(b"streamed-audio")

    path = storage.write_upload_stream(
        task_id="abc12345",
        filename="../../nested/clip.wav",
        stream=source,
        chunk_size=4,
    )

    assert path.name == "clip.wav"
    assert path.parent == tmp_path / "uploads" / "abc12345"
    assert path.read_bytes() == b"streamed-audio"
