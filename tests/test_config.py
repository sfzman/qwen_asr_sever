from pathlib import Path

from app.config import AppSettings, detect_runtime, resolve_model_name


def test_detect_runtime_prefers_cuda_then_mps_then_cpu():
    class DummyMPS:
        @staticmethod
        def is_available() -> bool:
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
            def is_available() -> bool:
                return False

    runtime = detect_runtime(DummyTorch())
    assert runtime.device == "mps"
    assert runtime.dtype == "fp16"


def test_app_settings_build_directories_under_data_root(tmp_path):
    settings = AppSettings(data_root=tmp_path)
    assert settings.uploads_dir == tmp_path / "uploads"
    assert settings.work_dir == tmp_path / "work"
    assert settings.results_dir == tmp_path / "results"


def test_resolve_model_name_prefers_local_model_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model_dir = tmp_path / "Qwen3-ASR-0.6B"
    model_dir.mkdir()

    assert resolve_model_name() == str(model_dir)


def test_resolve_model_name_prefers_environment_model_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env_model = tmp_path / "custom-model"
    monkeypatch.setenv("QWEN_ASR_MODEL", str(env_model))

    assert resolve_model_name() == str(env_model)


def test_app_settings_reads_debug_flag_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_ASR_DEBUG", "1")

    settings = AppSettings(data_root=tmp_path / "data")

    assert settings.debug is True


def test_app_settings_uses_shorter_default_chunking_for_local_asr(tmp_path):
    settings = AppSettings(data_root=tmp_path / "data")

    assert settings.target_chunk_seconds == 45.0
    assert settings.max_chunk_seconds == 60.0
    assert settings.max_new_tokens == 8192
