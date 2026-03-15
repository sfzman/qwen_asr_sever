from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".opus"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


@dataclass(frozen=True)
class PreparedMedia:
    source_path: Path
    media_type: str
    duration: float
    silence_ranges: list[tuple[float, float]]
    chunk_plan: list[tuple[float, float]]
    extracted_audio_path: Path | None
    normalized_audio_path: Path
    chunk_paths: list[Path]


def classify_media_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    raise ValueError(f"Unsupported media type: {suffix}")


def parse_silencedetect_output(output: str) -> list[tuple[float, float]]:
    silence_start: float | None = None
    ranges: list[tuple[float, float]] = []

    for line in output.splitlines():
        start_match = SILENCE_START_RE.search(line)
        if start_match:
            silence_start = float(start_match.group(1))
            continue

        end_match = SILENCE_END_RE.search(line)
        if end_match and silence_start is not None:
            ranges.append((silence_start, float(end_match.group(1))))
            silence_start = None

    return ranges


def build_chunk_plan(
    duration: float,
    silence_ranges: list[tuple[float, float]],
    target_seconds: float,
    max_seconds: float,
    min_chunk_seconds: float = 20.0,
) -> list[tuple[float, float]]:
    if duration <= max_seconds:
        return [(0.0, duration)]

    cut_points = sorted(end for _, end in silence_ranges if 0.0 < end < duration)
    chunks: list[tuple[float, float]] = []
    start = 0.0

    while start < duration:
        remaining = duration - start
        if remaining <= max_seconds:
            chunks.append((round(start, 3), round(duration, 3)))
            break

        target_cut = start + target_seconds
        max_cut = min(duration, start + max_seconds)
        in_window = [point for point in cut_points if target_cut <= point <= max_cut]
        if in_window:
            cut = min(in_window, key=lambda point: abs(point - target_cut))
        else:
            earlier = [
                point
                for point in cut_points
                if start + min_chunk_seconds <= point < target_cut
            ]
            cut = earlier[-1] if earlier else max_cut

        if cut <= start:
            cut = max_cut

        chunks.append((round(start, 3), round(cut, 3)))
        start = cut

    return chunks


class MediaProcessor:
    def __init__(
        self,
        sample_rate: int,
        target_chunk_seconds: float,
        max_chunk_seconds: float,
        min_silence_duration: float,
        silence_noise_level: str,
        ffmpeg_binary: str = "ffmpeg",
        ffprobe_binary: str = "ffprobe",
    ) -> None:
        self.sample_rate = sample_rate
        self.target_chunk_seconds = target_chunk_seconds
        self.max_chunk_seconds = max_chunk_seconds
        self.min_silence_duration = min_silence_duration
        self.silence_noise_level = silence_noise_level
        self.ffmpeg_binary = ffmpeg_binary
        self.ffprobe_binary = ffprobe_binary

    def ffmpeg_available(self) -> bool:
        return bool(shutil.which(self.ffmpeg_binary) and shutil.which(self.ffprobe_binary))

    def prepare_chunks(self, source_path: Path, media_type: str, work_dir: Path) -> PreparedMedia:
        if not self.ffmpeg_available():
            raise RuntimeError("ffmpeg and ffprobe must be available in PATH")

        work_dir.mkdir(parents=True, exist_ok=True)
        normalized_source = source_path
        extracted_audio_path = None
        if media_type == "video":
            extracted_audio_path = work_dir / "extracted.wav"
            normalized_source = self.extract_audio_from_video(source_path, extracted_audio_path)

        normalized_audio = self.normalize_audio(normalized_source, work_dir / "normalized.wav")
        duration = self.get_duration(normalized_audio)
        silence_ranges = self.detect_silence(normalized_audio)
        chunk_plan = build_chunk_plan(
            duration=duration,
            silence_ranges=silence_ranges,
            target_seconds=self.target_chunk_seconds,
            max_seconds=self.max_chunk_seconds,
        )
        if len(chunk_plan) == 1:
            chunk_paths = [normalized_audio]
        else:
            chunk_paths = self.split_audio(normalized_audio, work_dir / "chunks", chunk_plan)

        return PreparedMedia(
            source_path=source_path,
            media_type=media_type,
            duration=duration,
            silence_ranges=silence_ranges,
            chunk_plan=chunk_plan,
            extracted_audio_path=extracted_audio_path,
            normalized_audio_path=normalized_audio,
            chunk_paths=chunk_paths,
        )

    def extract_audio_from_video(self, source_path: Path, output_path: Path) -> Path:
        self._run_command(
            [
                self.ffmpeg_binary,
                "-y",
                "-i",
                str(source_path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                str(output_path),
            ]
        )
        return output_path

    def normalize_audio(self, source_path: Path, output_path: Path) -> Path:
        self._run_command(
            [
                self.ffmpeg_binary,
                "-y",
                "-i",
                str(source_path),
                "-ac",
                "1",
                "-ar",
                str(self.sample_rate),
                str(output_path),
            ]
        )
        return output_path

    def get_duration(self, source_path: Path) -> float:
        result = self._run_command(
            [
                self.ffprobe_binary,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(source_path),
            ]
        )
        return float(result.stdout.strip())

    def detect_silence(self, source_path: Path) -> list[tuple[float, float]]:
        result = self._run_command(
            [
                self.ffmpeg_binary,
                "-i",
                str(source_path),
                "-af",
                f"silencedetect=noise={self.silence_noise_level}:d={self.min_silence_duration}",
                "-f",
                "null",
                "-",
            ],
            check=False,
        )
        return parse_silencedetect_output(result.stderr)

    def split_audio(
        self,
        source_path: Path,
        output_dir: Path,
        chunk_plan: list[tuple[float, float]],
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        chunk_paths: list[Path] = []
        for index, (start, end) in enumerate(chunk_plan, start=1):
            chunk_path = output_dir / f"chunk_{index:03d}.wav"
            self._run_command(
                [
                    self.ffmpeg_binary,
                    "-y",
                    "-i",
                    str(source_path),
                    "-ss",
                    f"{start:.3f}",
                    "-to",
                    f"{end:.3f}",
                    "-acodec",
                    "pcm_s16le",
                    str(chunk_path),
                ]
            )
            chunk_paths.append(chunk_path)
        return chunk_paths

    def _run_command(self, command: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if check and result.returncode != 0:
            message = result.stderr.strip() or result.stdout.strip() or "command failed"
            raise RuntimeError(message)
        return result
