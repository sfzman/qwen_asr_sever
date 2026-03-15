from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.media import classify_media_type
from app.models import TERMINAL_STATUSES, new_task_id, utc_timestamp
from app.queue_manager import QueueFullError


async def process_task(record, settings, storage, media, asr, queue) -> None:
    work_dir = storage.work_path(record.task_id)
    debug_payload = {
        "task_id": record.task_id,
        "phase": "preparing_media",
        "debug_enabled": settings.debug,
        "source_path": str(record.source_path),
        "media_type": record.media_type,
        "language_hint": record.language,
        "work_dir": str(work_dir),
        "timestamp": utc_timestamp(),
    }
    if settings.debug:
        storage.save_debug_info(record.task_id, debug_payload)

    try:
        prepared = await asyncio.to_thread(
            media.prepare_chunks,
            record.source_path,
            record.media_type,
            work_dir,
        )
        debug_payload.update(
            {
                "phase": "transcribing",
                "duration": prepared.duration,
                "silence_ranges": prepared.silence_ranges,
                "chunk_plan": prepared.chunk_plan,
                "extracted_audio_path": str(prepared.extracted_audio_path) if prepared.extracted_audio_path else None,
                "normalized_audio_path": str(prepared.normalized_audio_path),
                "chunk_paths": [str(path) for path in prepared.chunk_paths],
            }
        )
        if settings.debug:
            storage.save_debug_info(record.task_id, debug_payload)

        transcript = await asyncio.to_thread(
            asr.transcribe_chunks,
            prepared.chunk_paths,
            record.language,
        )
        debug_payload.update(
            {
                "phase": "completed",
                "chunk_results": transcript.get("chunks", []),
                "result_language": transcript["language"],
                "result_text": transcript["text"],
            }
        )
        if settings.debug:
            storage.save_debug_info(record.task_id, debug_payload)

        payload = {
            "task_id": record.task_id,
            "status": "completed",
            "language": transcript["language"],
            "text": transcript["text"],
            "timestamp": utc_timestamp(),
        }
        if settings.debug:
            payload["debug_dir"] = str(work_dir)
        storage.save_result(payload)
        queue.mark_completed(record.task_id, payload)
    except Exception as exc:
        debug_payload.update(
            {
                "phase": "failed",
                "error": str(exc),
            }
        )
        if settings.debug:
            storage.save_debug_info(record.task_id, debug_payload)

        payload = {
            "task_id": record.task_id,
            "status": "failed",
            "error": str(exc),
            "timestamp": utc_timestamp(),
        }
        if settings.debug:
            payload["debug_dir"] = str(work_dir)
        storage.save_result(payload)
        queue.mark_failed(record.task_id, payload)
    finally:
        storage.cleanup_task(record.task_id, keep_artifacts=settings.debug)


async def worker_loop(app) -> None:
    settings = app.state.settings
    queue = app.state.queue_manager
    storage = app.state.storage_manager
    media = app.state.media_processor
    asr = app.state.asr_service

    while True:
        record = queue.pop_next()
        if record is None:
            await asyncio.sleep(settings.worker_poll_seconds)
            continue

        await process_task(record, settings, storage, media, asr, queue)


def build_router() -> APIRouter:
    router = APIRouter()

    @router.get("/")
    async def root(request: Request):
        return FileResponse(request.app.state.settings.static_dir / "index.html")

    @router.get("/health")
    async def health(request: Request):
        asr_health = request.app.state.asr_service.health()
        payload = {
            "status": asr_health["status"],
            "model_loaded": asr_health["model_loaded"],
            "debug": request.app.state.settings.debug,
            "timestamp": utc_timestamp(),
        }
        return payload

    @router.get("/queue")
    async def queue_snapshot(request: Request):
        queue = request.app.state.queue_manager
        return {
            "queue_size": queue.queue_size(),
            "max_size": queue.max_size,
            "tasks": queue.queue_snapshot(),
        }

    @router.get("/tasks")
    async def tasks(request: Request):
        queue = request.app.state.queue_manager
        storage = request.app.state.storage_manager
        tasks_payload = {task.task_id: task.to_task_payload() for task in queue.list_tasks()}
        for result in storage.list_results():
            tasks_payload.setdefault(
                result["task_id"],
                {
                    "task_id": result["task_id"],
                    "status": result["status"],
                    "result": result,
                },
            )
        return {"tasks": list(tasks_payload.values())}

    @router.get("/status/{task_id}")
    async def status(task_id: str, request: Request):
        queue = request.app.state.queue_manager
        storage = request.app.state.storage_manager
        record = queue.get(task_id)
        if record is not None:
            return record.to_status_payload()

        stored = storage.load_result(task_id)
        if stored is not None:
            return stored
        raise HTTPException(status_code=404, detail="Task not found")

    @router.get("/result/{task_id}")
    async def result(task_id: str, request: Request):
        queue = request.app.state.queue_manager
        storage = request.app.state.storage_manager
        record = queue.get(task_id)
        if record is not None and record.status in TERMINAL_STATUSES and record.result is not None:
            return record.result

        stored = storage.load_result(task_id)
        if stored is not None:
            return stored

        if record is not None:
            return {"task_id": record.task_id, "status": record.status}

        raise HTTPException(status_code=404, detail="Task not found")

    @router.post("/submit")
    async def submit(
        request: Request,
        audio: UploadFile = File(...),
        language: str | None = None,
    ):
        if not audio.filename:
            raise HTTPException(status_code=400, detail="Missing filename")

        task_id = new_task_id()
        storage = request.app.state.storage_manager
        queue = request.app.state.queue_manager

        try:
            media_type = classify_media_type(Path(audio.filename))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        source_path = storage.write_upload_stream(task_id, audio.filename, audio.file)
        if source_path.stat().st_size == 0:
            storage.cleanup_task(task_id)
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        try:
            queue.submit(
                source_path=source_path,
                language=language,
                media_type=media_type,
                task_id=task_id,
            )
        except QueueFullError:
            storage.cleanup_task(task_id)
            return JSONResponse(
                status_code=503,
                content={
                    "error": "Queue is full, please try again later",
                    "queue_size": queue.queue_size(),
                    "max_size": queue.max_size,
                },
            )

        return {
            "task_id": task_id,
            "status": "pending",
            "message": "Task submitted successfully",
        }

    return router
