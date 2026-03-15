from __future__ import annotations

import json
import re
import shutil
from pathlib import Path


SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    candidate = Path(filename).name.strip()
    if not candidate:
        candidate = "upload.bin"
    sanitized = SAFE_FILENAME_RE.sub("_", candidate)
    return sanitized or "upload.bin"


class ResultStore:
    def __init__(self, results_dir: Path) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def save(self, payload: dict) -> Path:
        task_id = payload["task_id"]
        path = self.results_dir / f"{task_id}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def load(self, task_id: str) -> dict | None:
        path = self.results_dir / f"{task_id}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def list_all(self) -> list[dict]:
        payloads = []
        for path in sorted(self.results_dir.glob("*.json")):
            payloads.append(json.loads(path.read_text(encoding="utf-8")))
        return payloads


class StorageManager:
    def __init__(self, uploads_dir: Path, work_dir: Path, results_dir: Path) -> None:
        self.uploads_dir = Path(uploads_dir)
        self.work_dir = Path(work_dir)
        self.results = ResultStore(results_dir)

        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def upload_path(self, task_id: str, filename: str) -> Path:
        directory = self.uploads_dir / task_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory / sanitize_filename(filename)

    def write_upload(self, task_id: str, filename: str, data: bytes) -> Path:
        path = self.upload_path(task_id, filename)
        path.write_bytes(data)
        return path

    def write_upload_stream(self, task_id: str, filename: str, stream, chunk_size: int = 1024 * 1024) -> Path:
        path = self.upload_path(task_id, filename)
        if hasattr(stream, "seek"):
            stream.seek(0)
        with path.open("wb") as handle:
            while True:
                chunk = stream.read(chunk_size)
                if not chunk:
                    break
                handle.write(chunk)
        return path

    def work_path(self, task_id: str) -> Path:
        directory = self.work_dir / task_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def save_result(self, payload: dict) -> Path:
        return self.results.save(payload)

    def save_debug_info(self, task_id: str, payload: dict) -> Path:
        debug_path = self.work_path(task_id) / "debug.json"
        debug_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return debug_path

    def load_result(self, task_id: str) -> dict | None:
        return self.results.load(task_id)

    def list_results(self) -> list[dict]:
        return self.results.list_all()

    def cleanup_task(self, task_id: str, keep_artifacts: bool = False) -> None:
        if keep_artifacts:
            return
        for base_dir in (self.uploads_dir / task_id, self.work_dir / task_id):
            if base_dir.exists():
                shutil.rmtree(base_dir)
