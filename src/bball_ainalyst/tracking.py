# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Turns per-frame detections into player tracks at full frame rate."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .motion import CameraTrack, warp


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


@dataclass
class Track:
    keys: list[tuple[int, int]] = field(default_factory=list)  # (keyframe, detection index)
    ids: Counter = field(default_factory=Counter)
    team: Counter = field(default_factory=Counter)
    number: Counter = field(default_factory=Counter)

    def add(self, k, i, det):
        self.keys.append((k, i))
        if det["id"]:
            self.ids[det["id"]] += 1
        if det["team"]:
            self.team[det["team"]] += 1
        if det["number"]:
            self.number[det["number"]] += 1


def _distance(a, b) -> float:
    """Gap between two boxes in units of their height; 0 = same place."""
    h = max(1.0, (a[3] - a[1] + b[3] - b[1]) / 2)
    foot = math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, a[3] - b[3]) / h
    return foot + 0.5 * abs(math.log(max(1.0, a[3] - a[1]) / max(1.0, b[3] - b[1])))


def link(keyframes: list[int], dets: dict[int, list[dict]], flow: dict[int, list[list]],
         cam: CameraTrack, fps: float) -> list[Track]:
    """Join detections of successive keyframes. Position (carried by optical flow)
    decides; the model's id, number and team break ties."""
    tracks: list[Track] = []
    live: list[tuple[Track, int, dict, list]] = []  # track, last keyframe, detection, predicted box
    for k in keyframes:
        here = dets.get(k, [])
        pairs = []
        for li, (tr, last, det, pred) in enumerate(live):
            if not cam.same_segment(last, k):
                continue
            gap = (k - last) / fps
            for i, d in enumerate(here):
                c = _distance(pred, d["box"])
                reach = 0.9 + 1.4 * max(0.0, gap - 0.25)
                # Two images per second: a runner can cover several body widths.
                if c > reach:
                    continue
                if d["id"] and tr.ids:
                    c += -0.35 if d["id"] == tr.ids.most_common(1)[0][0] else 0.25
                if d["number"] and tr.number:
                    c += -0.3 if d["number"] == tr.number.most_common(1)[0][0] else 0.6
                if d["team"] and tr.team and d["team"] != tr.team.most_common(1)[0][0]:
                    c += 0.8
                pairs.append((c, li, i))
        used_l, used_d, nxt = set(), set(), []
        for c, li, i in sorted(pairs):
            if li in used_l or i in used_d or c > 1.6:
                continue
            used_l.add(li)
            used_d.add(i)
            live[li][0].add(k, i, here[i])
            nxt.append((live[li][0], k, here[i], _ahead(flow, k, i, here[i])))
        for i, d in enumerate(here):
            if i not in used_d:
                t = Track()
                t.add(k, i, d)
                tracks.append(t)
                nxt.append((t, k, d, _ahead(flow, k, i, d)))
        for li, item in enumerate(live):
            if li not in used_l and (k - item[1]) / fps <= 1.6:
                nxt.append(item)  # briefly hidden
        live = nxt
    return tracks


def _ahead(flow, k, i, det):
    paths = flow.get(k)
    return paths[i][-1] if paths and i < len(paths) else det["box"]


def identify(tracks: list[Track], roster: list[dict]) -> list[dict]:
    """Merge track fragments into players. Returns [{id, team, number, name, tracks}]."""
    by_number = {(p["team"], p["number"]): p["id"] for p in roster if p["number"]}
    groups: dict[str, list[Track]] = {}
    loose = []
    for t in sorted(tracks, key=lambda t: -len(t.keys)):
        team = t.team.most_common(1)[0][0] if t.team else ""
        pid = ""
        if t.number:
            pid = by_number.get((team, t.number.most_common(1)[0][0]), "")
        if not pid and t.ids:
            top, votes = t.ids.most_common(1)[0]
            if votes >= 0.5 * sum(t.ids.values()) and any(p["id"] == top for p in roster):
                pid = top
        spans = {k for k, _ in t.keys}
        if pid and not any(spans & {k for k, _ in o.keys} for o in groups.get(pid, [])):
            groups.setdefault(pid, []).append(t)
        else:
            loose.append(t)
    if len(roster) == 1:  # one-player session: everything that does not overlap is that player
        pid = roster[0]["id"]
        for t in list(loose):
            spans = {k for k, _ in t.keys}
            if not any(spans & {k for k, _ in o.keys} for o in groups.get(pid, [])):
                groups.setdefault(pid, []).append(t)
                loose.remove(t)
    known = {p["id"]: p for p in roster}
    players = [{**{k: known[pid][k] for k in ("id", "team", "number", "name", "description")}, "tracks": ts}
               for pid, ts in groups.items()]
    n = max([int(p["id"][1:]) for p in roster if p["id"][1:].isdigit()] or [0])
    for t in loose:
        if len(t.keys) < 4:
            continue  # a glimpse, not a player
        n += 1
        players.append({"id": f"P{n}", "team": t.team.most_common(1)[0][0] if t.team else "",
                        "number": t.number.most_common(1)[0][0] if t.number else "",
                        "name": "", "description": "", "tracks": [t]})
    return sorted(players, key=lambda p: (p["team"], int(p["id"][1:]) if p["id"][1:].isdigit() else 0))


def densify(tracks: list[Track], dets: dict[int, list[dict]], flow: dict[int, list[list]],
            cam: CameraTrack, fps: float) -> dict[int, list[float]]:
    """A box for every frame. Optical flow supplies the movement, the detections a
    slowly varying correction: each single box may be several pixels off, and
    following them exactly would read as running."""
    out: dict[int, list[float]] = {}
    for t in tracks:
        chain = [t.keys[0]]
        for (a, i), (b, j) in zip(t.keys, t.keys[1:]):
            paths = flow.get(a) or []
            path = paths[i] if i < len(paths) else None
            box_a, box_b = np.array(dets[a][i]["box"]), np.array(dets[b][j]["box"])
            joined = cam.same_segment(a, b) and (b - a) / fps <= 1.7
            if joined and path and len(path) == b - a + 1 and \
                    np.abs(box_b - path[-1]).max() < 0.22 * (box_b[3] - box_b[1]):
                chain.append((b, j))
                continue
            _fill(out, chain, dets, flow, fps)
            chain = [(b, j)]
            if joined:  # hidden or lost in between: straight line, in a common camera frame
                M = cam.between(b, a)
                end = np.array([*warp(M, *box_b[:2]), *warp(M, *box_b[2:])])
                for s in range(1, b - a):
                    mid = box_a + s / (b - a) * (end - box_a)
                    back = cam.between(a, a + s)
                    out[a + s] = [*warp(back, *mid[:2]), *warp(back, *mid[2:])]
        _fill(out, chain, dets, flow, fps)
    return out


def _fill(out, chain, dets, flow, fps, sigma=0.6) -> None:
    keys = np.array([k for k, _ in chain])
    boxes = np.array([dets[k][i]["box"] for k, i in chain], float)
    steps = [np.array(flow[k][i]) for k, i in chain[:-1]]
    moved = np.zeros_like(boxes)
    for n, p in enumerate(steps):
        moved[n + 1] = moved[n] + p[-1] - p[0]
    w = np.exp(-0.5 * ((keys[:, None] - keys[None]) / (sigma * fps)) ** 2)
    offset = (w @ (boxes - moved)) / w.sum(1, keepdims=True)
    for n, p in enumerate(steps):
        for s in range(len(p) - 1):
            part = s / (len(p) - 1)
            out[int(keys[n]) + s] = (moved[n] + p[s] - p[0] + (1 - part) * offset[n] + part * offset[n + 1]).tolist()
    out[int(keys[-1])] = (moved[-1] + offset[-1]).tolist()
