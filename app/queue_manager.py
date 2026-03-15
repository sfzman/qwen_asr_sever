from __future__ import annotations

from collections import deque
from threading import Lock

from app.models import TERMINAL_STATUSES, TaskRecord, new_task_id


class QueueFullError(Exception):
    """Raised when the task queue has no remaining capacity."""


class TaskQueue:
    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self._pending: deque[str] = deque()
        self._tasks: dict[str, TaskRecord] = {}
        self._lock = Lock()

    def submit(
        self,
        source_path,
        language: str | None,
        media_type: str,
        task_id: str | None = None,
    ) -> TaskRecord:
        with self._lock:
            if self._active_count() >= self.max_size:
                raise QueueFullError()

            record = TaskRecord(
                task_id=task_id or new_task_id(),
                source_path=source_path,
                media_type=media_type,
                language=language,
            )
            self._pending.append(record.task_id)
            self._tasks[record.task_id] = record
            return record

    def _active_count(self) -> int:
        return sum(1 for task in self._tasks.values() if task.status not in TERMINAL_STATUSES)

    def pop_next(self) -> TaskRecord | None:
        with self._lock:
            if not self._pending:
                return None
            task_id = self._pending.popleft()
            record = self._tasks[task_id]
            record.status = "processing"
            record.touch()
            return record

    def mark_completed(self, task_id: str, payload: dict) -> None:
        with self._lock:
            record = self._tasks[task_id]
            record.status = "completed"
            record.result = payload
            record.touch()

    def mark_failed(self, task_id: str, payload: dict) -> None:
        with self._lock:
            record = self._tasks[task_id]
            record.status = "failed"
            record.result = payload
            record.touch()

    def get(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            return self._tasks.get(task_id)

    def list_tasks(self) -> list[TaskRecord]:
        with self._lock:
            return list(self._tasks.values())

    def queue_size(self) -> int:
        with self._lock:
            return len(self._pending)

    def queue_snapshot(self) -> dict[str, str]:
        with self._lock:
            snapshot = {task_id: self._tasks[task_id].status for task_id in self._pending}
            for task in self._tasks.values():
                if task.status not in TERMINAL_STATUSES and task.task_id not in snapshot:
                    snapshot[task.task_id] = task.status
            return snapshot
