# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""A plain text log of one analysis: stages, retries, waits, parts left out and how it ended.

Each line is written at once, so the log tells what happened even when the app itself
stopped half way. API keys never appear in it.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

KEEP = 50  # logs kept per video; older ones are removed


class RunLog:
    def __init__(self, folder: Path, kind: str):
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.path = folder / f"{stamp}-{kind}.log"
        n = 1
        while self.path.exists():
            n += 1
            self.path = folder / f"{stamp}-{n}-{kind}.log"
        self._lock = threading.Lock()
        for old in sorted(folder.glob("*.log"))[:-KEEP]:
            old.unlink(missing_ok=True)

    @property
    def name(self) -> str:
        return self.path.name

    def __call__(self, line: str) -> None:
        text = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(line).split()) + "\n"
        with self._lock:
            try:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(text)
            except OSError:  # a full disk must not stop the analysis as well
                pass
