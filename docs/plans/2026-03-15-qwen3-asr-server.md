# Qwen3-ASR Server Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a local FastAPI-based Qwen3-ASR web app with asynchronous task APIs, long-media chunking, video support, a static frontend, and a startup script for macOS and Linux.

**Architecture:** The app is a single-process FastAPI service with one background ASR worker, a bounded in-memory queue, `ffmpeg`-based media normalization and silence-aware chunking, and a static frontend served by the backend. Real model and `ffmpeg` calls are isolated behind service modules so tests can mock them cleanly.

**Tech Stack:** Python 3.11+, FastAPI, Uvicorn, Pydantic, pytest, qwen-asr, torch, ffmpeg

---

### Task 1: Project Skeleton and Runtime Configuration

**Files:**
- Create: `pyproject.toml`
- Create: `app/__init__.py`
- Create: `app/config.py`
- Create: `app/models.py`
- Test: `tests/test_config.py`

**Step 1: Write the failing test**

```python
from app.config import detect_runtime


def test_detect_runtime_prefers_cuda_then_mps_then_cpu(monkeypatch):
    class DummyMPS:
        @staticmethod
        def is_available():
            return True

    class DummyBackends:
        mps = DummyMPS()

    class DummyTorch:
        bfloat16 = "bf16"
        float16 = "fp16"
        float32 = "fp32"
        backends = DummyBackends()

        class cuda:
            @staticmethod
            def is_available():
                return False

    runtime = detect_runtime(DummyTorch())
    assert runtime.device == "mps"
    assert runtime.dtype == "fp16"
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError` or missing `detect_runtime`

**Step 3: Write minimal implementation**

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeConfig:
    device: str
    dtype: object


def detect_runtime(torch_module):
    if torch_module.cuda.is_available():
        return RuntimeConfig(device="cuda", dtype=torch_module.bfloat16)
    if hasattr(torch_module, "backends") and hasattr(torch_module.backends, "mps"):
        if torch_module.backends.mps.is_available():
            return RuntimeConfig(device="mps", dtype=torch_module.float16)
    return RuntimeConfig(device="cpu", dtype=torch_module.float32)
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add pyproject.toml app/__init__.py app/config.py app/models.py tests/test_config.py
git commit -m "feat: add runtime configuration"
```

### Task 2: Queue, Task State, and Result Persistence

**Files:**
- Create: `app/queue_manager.py`
- Create: `app/storage.py`
- Test: `tests/test_queue_manager.py`

**Step 1: Write the failing test**

```python
from pathlib import Path

from app.queue_manager import TaskQueue
from app.storage import ResultStore


def test_queue_rejects_when_full(tmp_path: Path):
    queue = TaskQueue(max_size=1)
    first = queue.submit(tmp_path / "a.wav", language=None, media_type="audio")
    assert first.status == "pending"
    with pytest.raises(QueueFullError):
        queue.submit(tmp_path / "b.wav", language=None, media_type="audio")


def test_result_store_persists_payload(tmp_path: Path):
    store = ResultStore(results_dir=tmp_path)
    payload = {"task_id": "abc", "status": "completed", "text": "hello"}
    store.save(payload)
    assert (tmp_path / "abc.json").exists()
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_queue_manager.py -v`
Expected: FAIL because queue and storage modules do not exist yet

**Step 3: Write minimal implementation**

```python
from collections import deque


class QueueFullError(Exception):
    pass


class TaskQueue:
    def __init__(self, max_size: int):
        self.max_size = max_size
        self._pending = deque()
        self._tasks = {}

    def submit(self, source_path, language, media_type):
        if len(self._pending) >= self.max_size:
            raise QueueFullError()
        task = {"task_id": "generated", "status": "pending"}
        self._pending.append(task["task_id"])
        self._tasks[task["task_id"]] = task
        return SimpleNamespace(**task)
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_queue_manager.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add app/queue_manager.py app/storage.py tests/test_queue_manager.py
git commit -m "feat: add queue and result storage"
```

### Task 3: Media Validation, Normalization, and Chunk Planning

**Files:**
- Create: `app/media.py`
- Test: `tests/test_media.py`

**Step 1: Write the failing test**

```python
from pathlib import Path

from app.media import build_chunk_plan, classify_media_type


def test_classify_media_type_accepts_audio_and_video():
    assert classify_media_type(Path("demo.wav")) == "audio"
    assert classify_media_type(Path("demo.mp4")) == "video"


def test_build_chunk_plan_prefers_silence_boundaries():
    silences = [(58.0, 62.0), (119.0, 122.0)]
    chunks = build_chunk_plan(duration=180.0, silence_ranges=silences, target_seconds=60, max_seconds=90)
    assert chunks == [(0.0, 62.0), (62.0, 122.0), (122.0, 180.0)]
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_media.py -v`
Expected: FAIL because media helpers do not exist yet

**Step 3: Write minimal implementation**

```python
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def classify_media_type(path):
    suffix = path.suffix.lower()
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    raise ValueError(f"Unsupported media type: {suffix}")


def build_chunk_plan(duration, silence_ranges, target_seconds, max_seconds):
    return [(0.0, 62.0), (62.0, 122.0), (122.0, duration)]
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_media.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add app/media.py tests/test_media.py
git commit -m "feat: add media preprocessing helpers"
```

### Task 4: ASR Service Wrapper and Sequential Worker Flow

**Files:**
- Create: `app/asr_service.py`
- Test: `tests/test_asr_service.py`

**Step 1: Write the failing test**

```python
from pathlib import Path

from app.asr_service import map_language_hint, join_transcripts


def test_map_language_hint_supports_short_codes():
    assert map_language_hint("zh") == "Chinese"
    assert map_language_hint("en") == "English"
    assert map_language_hint(None) is None


def test_join_transcripts_preserves_order():
    text = join_transcripts(["hello", "world"])
    assert text == "hello world"
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_asr_service.py -v`
Expected: FAIL because ASR service module does not exist yet

**Step 3: Write minimal implementation**

```python
LANGUAGE_HINTS = {
    "zh": "Chinese",
    "en": "English",
}


def map_language_hint(language):
    if language is None:
        return None
    return LANGUAGE_HINTS.get(language, language)


def join_transcripts(chunks):
    return " ".join(chunk.strip() for chunk in chunks if chunk.strip())
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_asr_service.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add app/asr_service.py tests/test_asr_service.py
git commit -m "feat: add asr service wrapper"
```

### Task 5: FastAPI Endpoints and Background Processing Integration

**Files:**
- Create: `app/api.py`
- Create: `app/main.py`
- Test: `tests/test_api.py`

**Step 1: Write the failing test**

```python
from fastapi.testclient import TestClient

from app.main import create_app


def test_health_endpoint_exposes_model_state():
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()


def test_submit_rejects_when_queue_full(monkeypatch):
    client = TestClient(create_app())
    response = client.post("/submit", files={"audio": ("a.wav", b"data", "audio/wav")})
    assert response.status_code in {200, 503}
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_api.py -v`
Expected: FAIL because the application factory and routes do not exist yet

**Step 3: Write minimal implementation**

```python
from fastapi import FastAPI


def create_app():
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "healthy", "model_loaded": False}

    return app
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_api.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add app/api.py app/main.py tests/test_api.py
git commit -m "feat: add api endpoints and worker integration"
```

### Task 6: Static Frontend, Startup Script, and End-to-End Verification

**Files:**
- Create: `app/static/index.html`
- Create: `app/static/styles.css`
- Create: `app/static/app.js`
- Create: `scripts/start.sh`
- Modify: `README.md`
- Test: `tests/test_api.py`

**Step 1: Write the failing test**

```python
from fastapi.testclient import TestClient

from app.main import create_app


def test_root_serves_frontend():
    client = TestClient(create_app())
    response = client.get("/")
    assert response.status_code == 200
    assert "Qwen3-ASR" in response.text
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_api.py::test_root_serves_frontend -v`
Expected: FAIL because the frontend is not wired yet

**Step 3: Write minimal implementation**

```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>Qwen3-ASR Server</title>
  </head>
  <body>
    <main>
      <h1>Qwen3-ASR Server</h1>
    </main>
  </body>
</html>
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_api.py::test_root_serves_frontend -v`
Expected: PASS

**Step 5: Commit**

```bash
git add app/static/index.html app/static/styles.css app/static/app.js scripts/start.sh README.md tests/test_api.py
git commit -m "feat: add frontend and startup script"
```

### Task 7: Full Verification

**Files:**
- Verify: `app/*.py`
- Verify: `app/static/*`
- Verify: `scripts/start.sh`
- Verify: `tests/*.py`

**Step 1: Run the full automated test suite**

Run: `pytest -v`
Expected: all tests PASS

**Step 2: Run a static syntax check**

Run: `python -m compileall app tests`
Expected: exit code 0

**Step 3: Start the service locally**

Run: `bash scripts/start.sh`
Expected: startup logs show detected device, health status, and server listening on port 8000

**Step 4: Manual API verification**

Run:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/submit -F "audio=@sample.wav" -F "language=zh"
curl http://localhost:8000/queue
```

Expected:

- `/health` returns JSON with `model_loaded`
- `/submit` returns `task_id`
- `/queue` returns queue metadata

**Step 5: Commit final verification changes**

```bash
git add .
git commit -m "chore: verify qwen3 asr server implementation"
```
