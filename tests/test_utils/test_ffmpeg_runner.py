import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from videocaptioner.core.utils.ffmpeg_runner import (
    FFmpegTimeout,
    escape_filter_path,
    ffmpeg_encode_timeout,
    prepare_filter_dir,
    prepare_filter_file,
    run_ffmpeg,
)


def _unescape(path: str) -> str:
    return path.replace(r"\:", ":").replace("\\", "/")


def test_escape_filter_path_colon_and_backslash():
    assert (
        escape_filter_path(r"D:\视频\字幕.ass") == r"D\:/视频/字幕.ass"
    )
    # Single quotes are intentionally not escaped here; prepare_filter_file
    # must stage such paths because FFmpeg cannot quote a quote.
    assert "'" in escape_filter_path("/tmp/O'Brien/x.ass")


def test_apostrophe_paths_are_staged(tmp_path):
    src_dir = tmp_path / "O'Brien"
    src_dir.mkdir()
    subtitle = src_dir / "subtitle.ass"
    subtitle.write_text("[Script Info]\n", encoding="utf-8")
    fonts = src_dir / "fonts"
    fonts.mkdir()
    (fonts / "font.txt").write_text("x", encoding="utf-8")

    ass_filter = prepare_filter_file(str(subtitle))
    fonts_filter = prepare_filter_dir(str(fonts))

    assert "'" not in ass_filter
    assert "'" not in fonts_filter
    assert Path(_unescape(ass_filter)).is_file()
    assert Path(_unescape(fonts_filter)).is_dir()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_ass_filter_with_apostrophe_path(tmp_path):
    src_dir = tmp_path / "O'Brien"
    src_dir.mkdir()
    subtitle = src_dir / "subtitle.ass"
    subtitle.write_text(
        """[Script Info]
ScriptType: v4.00+
PlayResX: 320
PlayResY: 240
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,test
""",
        encoding="utf-8",
    )
    fonts = src_dir / "fonts"
    fonts.mkdir()

    vf = (
        f"ass='{prepare_filter_file(str(subtitle))}':"
        f"fontsdir='{prepare_filter_dir(str(fonts))}'"
    )
    output = tmp_path / "out.mp4"
    result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:d=1",
            "-vf",
            vf,
            "-frames:v",
            "1",
            str(output),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 0, result.stderr
    assert output.is_file() and output.stat().st_size > 0


def test_probe_timeout_kills_ffmpeg(monkeypatch):
    monkeypatch.setattr(
        "videocaptioner.core.utils.ffmpeg_runner.FFMPEG_PROBE_TIMEOUT", 1
    )
    with pytest.raises(FFmpegTimeout):
        run_ffmpeg(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            probe=True,
            capture_output=True,
        )


def test_encode_timeout_env_override(monkeypatch):
    monkeypatch.setenv("VIDEOCAPTIONER_FFMPEG_TIMEOUT", "45")
    assert ffmpeg_encode_timeout() == 45
    monkeypatch.setenv("VIDEOCAPTIONER_FFMPEG_TIMEOUT", "not-a-number")
    assert ffmpeg_encode_timeout() == 7200
    monkeypatch.delenv("VIDEOCAPTIONER_FFMPEG_TIMEOUT")
    assert ffmpeg_encode_timeout() == 7200


def test_run_ffmpeg_normal_return():
    result = run_ffmpeg(
        [sys.executable, "-c", "print('ok')"],
        probe=True,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "ok" in result.stdout
