from pathlib import Path

import pytest

from app.media import build_chunk_plan, classify_media_type, parse_silencedetect_output


def test_classify_media_type_accepts_audio_and_video():
    assert classify_media_type(Path("demo.wav")) == "audio"
    assert classify_media_type(Path("demo.mp4")) == "video"


def test_classify_media_type_rejects_unknown_extension():
    with pytest.raises(ValueError):
        classify_media_type(Path("demo.txt"))


def test_build_chunk_plan_prefers_silence_boundaries():
    silences = [(58.0, 62.0), (119.0, 122.0)]
    chunks = build_chunk_plan(
        duration=180.0,
        silence_ranges=silences,
        target_seconds=60.0,
        max_seconds=90.0,
    )
    assert chunks == [(0.0, 62.0), (62.0, 122.0), (122.0, 180.0)]


def test_parse_silencedetect_output_pairs_starts_and_ends():
    output = """
    [silencedetect @ 0x1] silence_start: 58.0
    [silencedetect @ 0x1] silence_end: 62.0 | silence_duration: 4.0
    [silencedetect @ 0x1] silence_start: 119.0
    [silencedetect @ 0x1] silence_end: 122.0 | silence_duration: 3.0
    """
    assert parse_silencedetect_output(output) == [(58.0, 62.0), (119.0, 122.0)]
