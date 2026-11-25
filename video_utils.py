import subprocess
from pathlib import Path


def get_video_duration(video_path: str | Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError as error:
        raise ValueError(f"ffprobe returned an invalid duration for {video_path}") from error
    if duration <= 0:
        raise ValueError(f"Video duration must be positive: {video_path}")
    return duration
