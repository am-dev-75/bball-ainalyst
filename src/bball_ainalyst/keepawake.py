# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Keeps the computer from going to sleep while a long job runs.

Each system has its own way: systemd-inhibit on Linux, caffeinate on macOS,
SetThreadExecutionState on Windows. Where none is available the job simply runs
without it. The display may still turn off; only sleep is held back.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading


class KeepAwake:
    def __init__(self):
        self._lock, self._count = threading.Lock(), 0
        self._proc: subprocess.Popen | None = None
        self._release: threading.Event | None = None

    def __enter__(self):
        with self._lock:
            self._count += 1
            if self._count == 1:
                self._start()
        return self

    def __exit__(self, *exc):
        with self._lock:
            self._count -= 1
            if self._count == 0:
                self._stop()

    @property
    def active(self) -> bool:
        return self._proc is not None or self._release is not None

    def _start(self):
        try:
            if sys.platform == "win32":
                self._release = threading.Event()
                threading.Thread(target=self._windows, args=(self._release,), daemon=True).start()
            elif sys.platform == "darwin" and shutil.which("caffeinate"):
                # -w: let go by itself should this program end without saying so.
                self._proc = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
            elif shutil.which("systemd-inhibit"):
                self._proc = subprocess.Popen(
                    ["systemd-inhibit", "--what=sleep:idle", "--who=Bball AInalyst", "--why=Analysing a video",
                     "--mode=block", "sleep", "infinity"],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            self._proc = None

    def _stop(self):
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if self._release:
            self._release.set()
            self._release = None

    @staticmethod
    def _windows(release: threading.Event):
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        # The request belongs to the thread that makes it, so this thread stays until released.
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        release.wait()
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


awake = KeepAwake()
