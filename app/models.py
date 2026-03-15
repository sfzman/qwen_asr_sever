from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


TERMINAL_STATUSES = {"completed", "failed"}


def new_task_id() -> str:
    return uuid4().hex[:8]


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class TaskRecord:
    task_id: str
    source_path: Path
    media_type: str
    language: str | None
    status: str = "pending"
    created_at: str = field(default_factory=utc_timestamp)
    updated_at: str = field(default_factory=utc_timestamp)
    result: dict[str, Any] | None = None

    def touch(self) -> None:
        self.updated_at = utc_timestamp()

    def to_status_payload(self) -> dict[str, Any]:
        payload = {
            "task_id": self.task_id,
            "status": self.status,
        }
        if self.result and self.status in TERMINAL_STATUSES:
            payload.update(self.result)
        return payload

    def to_task_payload(self) -> dict[str, Any]:
        payload = {
            "task_id": self.task_id,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        if self.result is not None:
            payload["result"] = self.result
        return payload

    def to_debug_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["source_path"] = str(self.source_path)
        return payload

