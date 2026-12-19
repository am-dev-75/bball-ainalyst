# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""The proxy shows the browser the same picture, frame for frame, that the analysis reads."""
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
import pytest

from bball_ainalyst import video

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


@pytest.fixture(scope="module")
def dvd(tmp_path_factory):
    """Like a DVD or TV recording: 720x576 pixels shown 16:9, the picture starting 0.72 s after the sound."""
    path = tmp_path_factory.mktemp("dvd") / "dvd.mpg"
    subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=720x576:rate=25:duration=4",
                    "-f", "lavfi", "-i", "sine=duration=5", "-vf", "setsar=64/45,setpts=PTS+0.72/TB", "-c:v", "mpeg2video", "-q:v", "2",
                    "-c:a", "mp2", str(path)], check=True)
    return path


def frames(path, numbers):
    cap, out = cv2.VideoCapture(str(path)), {}
    for n in range(max(numbers) + 1):
        ok, img = cap.read()
        assert ok
        if n in numbers:
            out[n] = cv2.cvtColor(cv2.resize(img, (128, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(float)
    return out


def test_proxy_has_square_pixels_and_starts_at_zero(dvd, tmp_path):
    starts = video.stream_starts(dvd)
    assert starts["video"] - starts["audio"] == pytest.approx(0.72, abs=0.05)
    info = video.make_proxy(dvd, tmp_path / "proxy.mp4")
    assert (info.width, info.height, info.frames) == (1024, 576, 100)
    assert video.proxy_is_current(tmp_path / "proxy.mp4") and not video.stream_starts(tmp_path / "proxy.mp4").get("video")
    # Frame n of the proxy is frame n of the recording, stretched as players show it.
    a, b = frames(dvd, [0, 37, 99]), frames(tmp_path / "proxy.mp4", [0, 36, 37, 38, 99])
    for n in (0, 37, 99):
        assert np.corrcoef(a[n].ravel(), b[n].ravel())[0, 1] > 0.97
    assert np.abs(a[37] - b[37]).mean() < np.abs(a[37] - b[36]).mean()
    assert np.abs(a[37] - b[37]).mean() < np.abs(a[37] - b[38]).mean()


def test_older_proxies_are_recognised(dvd, tmp_path):
    old = tmp_path / "old.mp4"  # as proxies were made before: pixel shape and start time kept
    subprocess.run([FFMPEG, "-v", "error", "-i", str(dvd), "-c:v", "libx264", "-c:a", "aac", str(old)], check=True)
    assert not video.proxy_is_current(old)
