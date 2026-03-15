# Qwen3-ASR Server Design

**Date:** 2026-03-15

## Goal

Build a local ASR web app in the current repository for macOS and Linux using `Qwen/Qwen3-ASR-0.6B`. The app must expose the previously defined asynchronous task API, support audio and video uploads, extract audio from video before transcription, persist completed results, and provide a simple browser UI plus a startup script.

## Context

The repository is effectively empty apart from `.gitignore`, so the implementation can define the project structure cleanly from scratch.

The user confirmed these product constraints:

- Use `FastAPI` for the backend.
- Use a simple static frontend instead of React.
- Support long audio and long video through automatic segmentation.
- Run locally with the plain `qwen-asr` package instead of `qwen-asr[vllm]`.
- Prefer device selection in this order: NVIDIA CUDA, then Apple MPS, then CPU.

## External Constraints

The design is based on official Qwen3-ASR materials:

- The Qwen3-ASR README documents local inference through `Qwen3ASRModel.from_pretrained(...)` and `model.transcribe(...)`, and notes that `max_new_tokens` should be increased for long audio.
- The same README shows that `language=None` enables auto language detection and that explicit language hints use human-readable names such as `"English"` and `"Chinese"`.
- The Qwen3-ASR Toolkit README requires `FFmpeg` for media handling and demonstrates splitting long audio/video into manageable units before transcription.

Implementation inference from those sources:

- The service should normalize all inputs into local audio files and pass local file paths into `model.transcribe(...)`.
- The public API can accept short ISO-style language codes from clients and map them to the language names expected by the model layer.
- For long media, local sequential chunking is more appropriate than parallel chunk inference because the service is intentionally single-worker and optimized for one local model instance.

## Architecture

The application consists of five layers:

1. HTTP API layer in `FastAPI`
2. Queue and task-state layer
3. Media preparation layer using `ffmpeg`
4. ASR inference layer wrapping `qwen-asr`
5. Static frontend served by the backend

The service runs as a single process with one background worker consuming a bounded in-memory queue. This matches the desired API behavior while avoiding concurrent model execution on a local machine.

## Directory Layout

```text
app/
  __init__.py
  main.py
  api.py
  config.py
  models.py
  queue_manager.py
  asr_service.py
  media.py
  storage.py
  static/
    index.html
    styles.css
    app.js
scripts/
  start.sh
tests/
  test_api.py
  test_asr_service.py
  test_media.py
  test_queue_manager.py
  test_config.py
docs/
  plans/
    2026-03-15-qwen3-asr-server-design.md
    2026-03-15-qwen3-asr-server.md
pyproject.toml
README.md
```

## Backend Responsibilities

### `app/config.py`

- Centralize runtime settings such as model name, queue size, directory paths, supported media extensions, maximum chunk length, target sample rate, and poll interval defaults.
- Detect the best available device in this order:
  - CUDA if `torch.cuda.is_available()`
  - MPS if `torch.backends.mps.is_available()`
  - CPU otherwise
- Choose dtype conservatively by device:
  - CUDA: `torch.bfloat16`
  - MPS: `torch.float16`
  - CPU: `torch.float32`

### `app/models.py`

- Define API response models and internal task/result records.
- Task statuses are:
  - `pending`
  - `processing`
  - `completed`
  - `failed`

### `app/queue_manager.py`

- Maintain task metadata in memory.
- Hold a bounded FIFO queue with a max size of 10.
- Expose operations for submit, start, complete, fail, list, and queue snapshot.

### `app/storage.py`

- Create and manage `uploads/`, `work/`, and `results/`.
- Persist finished or failed result payloads as `results/<task_id>.json`.
- Remove temporary upload and work directories after processing.

### `app/media.py`

- Validate audio/video file extensions and content types.
- Convert input media into a normalized `wav` file using `ffmpeg`.
- Extract audio from video when needed.
- Build chunk plans for long media using:
  - silence detection from `ffmpeg`
  - a target chunk size
  - a hard max chunk size fallback when no silence is detected
- Produce ordered chunk file paths for downstream transcription.

### `app/asr_service.py`

- Load the Qwen model lazily during service startup.
- Expose health information about model load state and device choice.
- Transcribe one normalized file or a sequence of chunk files.
- Map incoming language codes to model hints:
  - `zh -> Chinese`
  - `en -> English`
  - additional straightforward mappings for languages listed by Qwen3-ASR
- Join chunk transcripts into one final transcript.
- Store the detected or forced language in the final result record.

### `app/api.py` and `app/main.py`

- Wire the API endpoints.
- Start the background worker on application startup.
- Serve the static frontend from `/`.
- Add CORS middleware.

## API Design

The implementation preserves the user-provided API contract:

- `GET /`
- `GET /health`
- `POST /submit`
- `GET /status/{task_id}`
- `GET /result/{task_id}`
- `GET /queue`
- `GET /tasks`

Response semantics:

- `POST /submit` returns immediately with `task_id` and `pending` if admitted.
- `GET /status/{task_id}` returns lightweight progress state.
- `GET /result/{task_id}` returns the full persisted result or failure payload.
- `GET /tasks` returns all known tasks from in-memory state plus persisted history discovered from `results/`.

## Data Flow

1. Client uploads an audio or video file to `POST /submit`.
2. Server validates the request and saves the raw file under `uploads/<task_id>/`.
3. If the queue is full, the server rejects the request with `503`.
4. Otherwise, the task enters the queue as `pending`.
5. The background worker marks the task `processing`.
6. Media is normalized:
   - video to audio when needed
   - then all audio to mono 16 kHz WAV
7. The normalized audio is analyzed for silence and split into chunks if required.
8. Each chunk is transcribed sequentially through the same model instance.
9. Chunk texts are concatenated into the final transcript.
10. The result payload is persisted as JSON.
11. Temporary media files are deleted.
12. Task status becomes `completed` or `failed`.

## Long-Media Strategy

The user explicitly asked for long audio and video support, so the first implementation should not rely on a naive whole-file transcription path alone.

The chunking policy:

- Use a target chunk duration around 90 to 120 seconds.
- Prefer cutting at nearby silence boundaries found via `ffmpeg silencedetect`.
- If no suitable silence exists, cut at a hard maximum duration to keep inference bounded.
- Keep chunk ordering stable and reassemble output in order.

This approach is a deliberate compromise:

- Simpler than adding a second VAD model dependency
- Safer for local hardware than huge end-to-end requests
- Better transcript boundaries than fixed blind slicing

## Error Handling

API and processing failures are surfaced explicitly:

- `400` for invalid uploads or unsupported parameters
- `404` for unknown task ids
- `503` for queue-full rejection
- `500` for unexpected processing or server errors

Service health behavior:

- If `ffmpeg` is missing, startup health should indicate unhealthy media processing.
- If the model fails to load, the service should still boot and expose `model_loaded=false` via `/health`.
- Failed tasks still produce a persisted JSON result with error text and timestamp.

## Frontend

The frontend is a single static page served by FastAPI.

Features:

- Upload audio or video files
- Optional language selector
- Immediate display of `task_id`
- Polling status updates
- Final transcript display with copy support
- Live queue status panel
- Manual task lookup by `task_id`

The UI should stay deliberately simple. There is no need for authentication, routing, or a frontend build tool in version one.

## Startup Script

`scripts/start.sh` will:

- Work on macOS and Linux
- Check that `ffmpeg` is installed
- Check that Python is available from the intended environment
- Create required directories if missing
- Print dependency guidance if `torch`, `fastapi`, `uvicorn`, or `qwen-asr` are not importable
- Start `uvicorn` on `0.0.0.0:8000`

Device detection remains inside Python, not inside the shell script.

## Testing Strategy

The implementation should follow TDD while avoiding heavy real-model tests in the unit suite.

Unit tests should cover:

- device and dtype selection
- queue admission and status transitions
- language mapping
- result persistence and cleanup
- media type classification
- silence parsing and chunk planning

Integration tests should cover:

- API response shapes for all endpoints
- submit and polling flow for audio files
- video upload flow through mocked `ffmpeg`
- failure propagation from media processing and model inference

The real model and `ffmpeg` should be mocked in automated tests. Manual verification can then use actual media on the local machine after the app is wired.

## Known Environment Risk

During design validation on 2026-03-15, `conda run -n qwen3-asr` did not find `qwen_asr` or `torch` from the current shell session. This suggests one of:

- the environment is missing packages
- the environment name is correct but the installed package is not importable
- the shell session is not resolving that environment the way expected

The implementation should therefore include explicit dependency checks and readable startup failures instead of assuming the environment is ready.

## Non-Goals for Version One

- distributed workers
- multi-process queue recovery
- authentication
- streaming ASR responses
- timestamp output
- automatic retry of failed tasks
- a React or Vite frontend

## Success Criteria

The first version is successful when:

- `scripts/start.sh` starts the service on macOS and Linux with readable diagnostics
- audio and video uploads both work
- long media is chunked and transcribed sequentially
- the documented task API behaves as specified
- results are persisted to `results/`
- the browser UI can upload, poll, and display transcripts
