# coding:utf-8
"""FFmpeg 子进程的超时保护。

探测类命令（读元数据、枚举编码器、截帧）正常情况下秒级返回，但 QSV/CUDA
会话卡死时会让调用线程永久阻塞，任务永远停在"合成中"。完整合成的耗时与
视频长度成正比，用环境变量可配的大超时兜底。
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

FFMPEG_PROBE_TIMEOUT = 30
FFMPEG_ENCODE_TIMEOUT_DEFAULT = 7200

# Single quotes cannot be escaped inside an FFmpeg filter option wrapped in
# '...'; such paths must be staged to a safe location instead.
_UNSAFE_FILTER_CHARS = ("'", "\n", "\r")


def ffmpeg_encode_timeout() -> int:
    """完整合成命令的超时秒数，VIDEOCAPTIONER_FFMPEG_TIMEOUT 可覆盖。"""
    raw = os.environ.get("VIDEOCAPTIONER_FFMPEG_TIMEOUT", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return FFMPEG_ENCODE_TIMEOUT_DEFAULT


class FFmpegTimeout(RuntimeError):
    """ffmpeg 超出 allotted 时间被 kill。"""


def run_ffmpeg(args, *, probe: bool = False, **kwargs):
    """subprocess.run 带硬超时；超时 kill 进程并抛 FFmpegTimeout。"""
    timeout = FFMPEG_PROBE_TIMEOUT if probe else ffmpeg_encode_timeout()
    try:
        return subprocess.run(args, timeout=timeout, **kwargs)
    except subprocess.TimeoutExpired as e:
        raise FFmpegTimeout(
            f"ffmpeg timed out after {timeout}s: "
            f"{subprocess.list2cmdline(args)[:300]}"
        ) from e


def escape_filter_path(path: str) -> str:
    """Escape a normal path for ``ass='...'`` / ``fontsdir='...'``.

    Only backslashes and colons are handled. Paths containing a single quote
    (or newline) cannot be quoted and must be staged with
    :func:`prepare_filter_file` / :func:`prepare_filter_dir`.
    """
    return str(path).replace("\\", "/").replace(":", r"\:")


def _needs_staging(path: Path) -> bool:
    text = str(path)
    return any(ch in text for ch in _UNSAFE_FILTER_CHARS)


def _short_path(path: Path) -> Path:
    if os.name != "nt":
        return path
    try:
        import ctypes

        buffer = ctypes.create_unicode_buffer(32768)
        if ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, len(buffer)):
            return Path(buffer.value)
    except Exception:
        pass
    return path


def _filter_cache_root() -> Path:
    """Return a writable cache directory whose path has no single quote."""
    temp_root = Path(tempfile.gettempdir()) / "videocaptioner_filter_cache"
    candidates: list[Path] = []
    if os.name == "nt":
        public = os.environ.get("PUBLIC") or r"C:\Users\Public"
        candidates.append(Path(public) / "VideoCaptioner" / "filter_cache")
    candidates.append(temp_root)
    try:
        temp_root.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    candidates.append(_short_path(temp_root))
    if os.name == "nt":
        program_data = os.environ.get("PROGRAMDATA") or r"C:\ProgramData"
        candidates.append(Path(program_data) / "VideoCaptioner" / "filter_cache")

    seen: set[str] = set()
    for root in candidates:
        key = str(root).lower()
        if key in seen or _needs_staging(root):
            continue
        seen.add(key)
        try:
            root.mkdir(parents=True, exist_ok=True)
            probe = root / f".write_test_{os.getpid()}"
            probe.write_text("", encoding="utf-8")
            probe.unlink()
            return root
        except OSError:
            continue
    raise RuntimeError(
        "Cannot find a safe temporary directory for FFmpeg filter paths; "
        "set PUBLIC or TMP to a path without a single quote"
    )


def _copy_atomic(source: Path, destination: Path) -> None:
    tmp = destination.with_name(
        f"{destination.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    if source.is_dir():
        shutil.copytree(source, tmp)
    else:
        shutil.copy2(source, tmp)
    if destination.exists():
        if tmp.is_dir():
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            tmp.unlink(missing_ok=True)
        return
    os.replace(tmp, destination)


def prepare_filter_file(path: str) -> str:
    """Return an escaped path safe inside ``ass='...'``.

    FFmpeg cannot escape a single quote inside a quoted filter option, so
    those paths are copied to an apostrophe-free cache and the copy is used
    instead. The cache key includes mtime/size, so a re-rendered subtitle
    gets a fresh copy.
    """
    source = Path(path)
    if not _needs_staging(source):
        return escape_filter_path(str(source))
    root = _filter_cache_root()
    stat = source.stat()
    key = hashlib.sha1(
        f"{source.resolve()}|{stat.st_mtime_ns}|{stat.st_size}".encode()
    ).hexdigest()[:16]
    destination = root / f"subtitle_{key}{source.suffix or '.ass'}"
    if not destination.exists():
        _copy_atomic(source, destination)
    return escape_filter_path(str(destination))


def prepare_filter_dir(path: str) -> str:
    """Return an escaped directory path safe inside ``fontsdir='...'``."""
    source = Path(path)
    if not _needs_staging(source):
        return escape_filter_path(str(source))
    root = _filter_cache_root()
    key = hashlib.sha1(str(source.resolve()).encode()).hexdigest()[:16]
    destination = root / f"fonts_{key}"
    if not destination.exists():
        _copy_atomic(source, destination)
    return escape_filter_path(str(destination))


def check_encode_deadline(process, cmd: list, started: float) -> None:
    """在编码进度读取循环里调用；超时则 kill 进程并抛 FFmpegTimeout。

    只能在读到输出行之后触发——ffmpeg 完全静默挂死时 readline 本身会阻塞，
    这种场景由探测阶段的短超时兜底。
    """
    limit = ffmpeg_encode_timeout()
    if time.monotonic() - started > limit:
        process.kill()
        try:
            process.wait(timeout=10)
        except Exception:
            pass
        raise FFmpegTimeout(
            f"ffmpeg timed out after {limit}s: {subprocess.list2cmdline(cmd)[:300]}"
        )
