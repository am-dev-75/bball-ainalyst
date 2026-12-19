# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Work in progress of one analysis, saved piece by piece so a long run that stops,
for whatever reason, continues from the last piece finished instead of from the start.

Answers from the model are cached elsewhere; this keeps the local work: camera
movement, ball blobs and player boxes carried between keyframes.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

CHUNK = 3000  # frames per piece: 100 s at 30 fps


class Checkpoints:
    def __init__(self, project: Path, start: int, end: int):
        self.root = project / "work"
        self.dir = self.root / f"{start}-{end}"

    def begin(self) -> None:
        """Keep the pieces of this range; those of other ranges cannot be reused."""
        if self.root.exists():
            for d in self.root.iterdir():
                if d != self.dir:
                    shutil.rmtree(d, ignore_errors=True)
        self.dir.mkdir(parents=True, exist_ok=True)

    def clear(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def load(self, name: str):
        path = self.dir / f"{name}.json"
        try:
            return json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):  # missing, or cut short by a crash
            return None

    def save(self, name: str, data) -> None:
        tmp = self.dir / f"{name}.json.tmp"
        tmp.write_text(json.dumps(data), "utf-8")
        tmp.replace(self.dir / f"{name}.json")

    def load_arrays(self, name: str) -> dict | None:
        try:
            with np.load(self.dir / f"{name}.npz") as z:
                return {k: z[k] for k in z.files}
        except (OSError, ValueError, EOFError):
            return None

    def save_arrays(self, name: str, **arrays) -> None:
        tmp = self.dir / f"{name}.tmp.npz"
        np.savez(tmp, **arrays)
        tmp.replace(self.dir / f"{name}.npz")


def fingerprint(data) -> str:
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


class NoCheckpoints:
    """Stands in when nothing should be kept: tests and one-off calls."""

    def load(self, name):
        return None

    def save(self, name, data):
        pass

    def load_arrays(self, name):
        return None

    def save_arrays(self, name, **arrays):
        pass
