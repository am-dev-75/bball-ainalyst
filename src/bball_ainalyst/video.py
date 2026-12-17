# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Video import and frame access. Every video is converted once to a constant frame
rate H.264 proxy, so frame numbers, browser playback and analysis always agree."""
from __future__ import annotations

import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

PROXY_EDGE = 1920


class VideoError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int

    @property
    def duration(self) -> float:
        return self.frames / self.fps


def make_proxy(src: Path, dst: Path, on_progress=lambda f: None) -> VideoInfo:
    cap = cv2.VideoCapture(str(src))
    src_fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    cap.release()
    fps = 30 if not src_fps or src_fps > 26 else (25 if src_fps > 24.5 else 24)
    tmp = dst.with_suffix(".part.mp4")
    e = PROXY_EDGE
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
           "-vf", f"fps={fps},scale='if(gte(iw,ih),min({e},iw),-2)':'if(gte(iw,ih),-2,min({e},ih))',"
                  "crop=trunc(iw/2)*2:trunc(ih/2)*2",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", str(fps), "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    total, tail, buf = 0.0, [], b""
    while chunk := proc.stderr.read(256):
        buf += chunk
        *lines, buf = re.split(rb"[\r\n]", buf)
        for raw in lines:
            line = raw.decode("utf-8", "replace")
            tail = (tail + [line])[-6:]
            if m := re.search(r"Duration: (\d+):(\d+):([\d.]+)", line):
                total = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
            if (m := re.search(r"time=(\d+):(\d+):([\d.]+)", line)) and total:
                on_progress(min(1.0, (int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])) / total))
    if proc.wait() != 0:
        tmp.unlink(missing_ok=True)
        raise VideoError("This file could not be read as a video. " + " ".join(tail[-2:]))
    tmp.replace(dst)
    return probe(dst)


def probe(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"Cannot open {path.name}")
    info = VideoInfo(int(cap.get(3)), int(cap.get(4)), float(cap.get(5)), int(cap.get(7)))
    cap.release()
    return info


def read_frames(path: Path, start: int, end: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame number, BGR image) for start <= n < end."""
    cap = cv2.VideoCapture(str(path))
    try:
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for n in range(start, end):
            ok, frame = cap.read()
            if not ok:
                return
            yield n, frame
    finally:
        cap.release()


def grab(path: Path, numbers) -> dict[int, np.ndarray]:
    """Random access to a few frames."""
    cap, out, pos = cv2.VideoCapture(str(path)), {}, -1
    try:
        for n in sorted(set(int(x) for x in numbers)):
            if pos < 0 or n < pos or n - pos > 60:
                cap.set(cv2.CAP_PROP_POS_FRAMES, n)
                pos = n
            while pos <= n:
                ok, frame = cap.read()
                pos += 1
                if not ok:
                    break
            if ok:
                out[n] = frame
    finally:
        cap.release()
    return out


def jpeg(frame: np.ndarray, size: tuple[int, int] | None = None, quality: int = 85) -> bytes:
    if size and (frame.shape[1], frame.shape[0]) != tuple(size):
        frame = cv2.resize(frame, tuple(size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise VideoError("Could not encode a frame")
    return buf.tobytes()
