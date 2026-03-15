from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import build_router, worker_loop
from app.asr_service import QwenASRService
from app.config import AppSettings, detect_runtime
from app.media import MediaProcessor
from app.queue_manager import TaskQueue
from app.storage import StorageManager


async def warm_model(asr_service) -> None:
    if not hasattr(asr_service, "load_model"):
        return

    try:
        await asyncio.to_thread(asr_service.load_model)
    except Exception:
        pass


def create_app(
    settings: AppSettings | None = None,
    *,
    queue_manager: TaskQueue | None = None,
    storage_manager: StorageManager | None = None,
    asr_service=None,
    media_processor: MediaProcessor | None = None,
    start_worker: bool = True,
) -> FastAPI:
    resolved_settings = settings or AppSettings()
    resolved_queue = queue_manager or TaskQueue(max_size=resolved_settings.queue_max)
    resolved_storage = storage_manager or StorageManager(
        uploads_dir=resolved_settings.uploads_dir,
        work_dir=resolved_settings.work_dir,
        results_dir=resolved_settings.results_dir,
    )
    resolved_media = media_processor or MediaProcessor(
        sample_rate=resolved_settings.sample_rate,
        target_chunk_seconds=resolved_settings.target_chunk_seconds,
        max_chunk_seconds=resolved_settings.max_chunk_seconds,
        min_silence_duration=resolved_settings.min_silence_duration,
        silence_noise_level=resolved_settings.silence_noise_level,
    )
    resolved_asr = asr_service
    if resolved_asr is None:
        resolved_asr = QwenASRService(
            model_name=resolved_settings.model_name,
            runtime=detect_runtime(),
            max_new_tokens=resolved_settings.max_new_tokens,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = resolved_settings
        app.state.queue_manager = resolved_queue
        app.state.storage_manager = resolved_storage
        app.state.media_processor = resolved_media
        app.state.asr_service = resolved_asr

        worker_task = None
        warmup_task = asyncio.create_task(warm_model(resolved_asr))
        if start_worker:
            worker_task = asyncio.create_task(worker_loop(app))

        yield

        warmup_task.cancel()
        with suppress(asyncio.CancelledError):
            await warmup_task

        if worker_task is not None:
            worker_task.cancel()
            with suppress(asyncio.CancelledError):
                await worker_task

    app = FastAPI(title="Qwen3-ASR API", lifespan=lifespan)
    app.state.settings = resolved_settings
    app.state.queue_manager = resolved_queue
    app.state.storage_manager = resolved_storage
    app.state.media_processor = resolved_media
    app.state.asr_service = resolved_asr
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.mount("/static", StaticFiles(directory=resolved_settings.static_dir), name="static")
    app.include_router(build_router())
    return app


app = create_app()
