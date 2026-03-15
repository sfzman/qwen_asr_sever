from app.config import AppSettings, detect_runtime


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
