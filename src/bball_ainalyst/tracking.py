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


def identify(tracks: list[Track], roster: list[dict], dets: dict[int, list[dict]], cam: CameraTrack,
             fps: float) -> list[dict]:
    """Join track fragments into players. Returns [{id, team, number, name, description, tracks}].

    The id the model gives a player in one request says little about the id it gives
    in the next: players of one team look alike in a description. So where a player
    is picks the fragment that continues him, a readable jersey number settles it,
    and the model's ids only tip the balance."""
    slots = [_Slot(p) for p in roster]
    n = max([int(p["id"][1:]) for p in roster if p["id"][1:].isdigit()] or [0])
    by_number = {(s.team, s.number): s for s in slots if s.number}
    rest = []
    # First the fragments whose jersey number was read often enough to be sure of.
    for t in sorted(tracks, key=lambda t: -len(t.keys)):
        num, sure = _number(t)
        s = by_number.get((_top(t.team), num)) if sure else None
        if s and s.free(t):
            s.add(t, dets, cam)
        else:
            rest.append(t)
    rest.sort(key=lambda t: (t.keys[0][0], -len(t.keys)))
    i = 0
    while i < len(rest):  # then in order of time, those starting together decided together
        batch = [t for t in rest[i:] if t.keys[0][0] == rest[i].keys[0][0]]
        i += len(batch)
        if len(roster) == 1:  # one-player session: everything that does not overlap is that player
            for t in batch:
                if slots[0].free(t):
                    slots[0].add(t, dets, cam)
            batch = [t for t in batch if t not in slots[0].tracks]
        pairs = sorted((_cost(t, s, by_number, dets, cam, fps), bi, si)
                       for bi, t in enumerate(batch) for si, s in enumerate(slots) if s.free(t))
        taken_t, taken_s = set(), set()
        for c, bi, si in pairs:
            # Five a side: with a whole team known, a fragment belongs to one of them
            # unless it plainly cannot.
            team = _top(batch[bi].team)
            full = team and sum(1 for s in slots if (s.team or _top(s.teams)) == team) >= 5
            if bi in taken_t or si in taken_s or c >= (_FULL if full else _NEW):
                continue
            taken_t.add(bi)
            taken_s.add(si)
            slots[si].add(batch[bi], dets, cam)
        for bi, t in enumerate(batch):
            if bi not in taken_t and len(t.keys) >= 4:  # a glimpse is not a player
                n += 1
                num, sure = _number(t)
                slots.append(_Slot({"id": f"P{n}", "team": _top(t.team), "number": num if sure else ""}))
                slots[-1].add(t, dets, cam)
    players = []
    used = {(s.team, s.number) for s in slots if s.number}
    for s in slots:
        if not s.tracks or (not s.roster and sum(len(t.keys) for t in s.tracks) < 4):
            continue
        num, votes = s.numbers.most_common(1)[0] if s.numbers else ("", 0)
        if s.number or votes < 3 or votes < 0.6 * sum(s.numbers.values()) or (s.team or _top(s.teams), num) in used:
            num = s.number
        used.add((s.team or _top(s.teams), num))
        players.append({"id": s.id, "team": s.team or _top(s.teams), "number": num, "name": s.name,
                        "description": s.description, "tracks": sorted(s.tracks, key=lambda t: t.keys[0][0])})
    return sorted(players, key=lambda p: (p["team"], int(p["id"][1:]) if p["id"][1:].isdigit() else 0))


_NEW = 0.6  # cost above which a fragment is taken for a player not seen before
_FULL = 1.8  # the same when his team already has five players


def _top(c: Counter) -> str:
    return c.most_common(1)[0][0] if c else ""


def _number(t: Track) -> tuple[str, bool]:
    """The number read most often, and whether it was read often and consistently enough."""
    if not t.number:
        return "", False
    num, votes = t.number.most_common(1)[0]
    return num, votes >= 2 and votes >= 0.6 * sum(t.number.values())


class _Slot:
    """One player and the fragments given to him so far."""

    def __init__(self, p: dict):
        self.id, self.team, self.number = p["id"], p.get("team", ""), p.get("number", "")
        self.name, self.description, self.roster = p.get("name", ""), p.get("description", ""), "name" in p
        self.tracks: list[Track] = []
        self.ends: list[tuple[int, int, list, list]] = []  # first key, last key, first box, last box
        self.numbers, self.teams = Counter(), Counter()

    def free(self, t: Track) -> bool:
        """Not seen elsewhere meanwhile. Where a track broke, the old and the new piece
        can both hold on to the player for a keyframe or two: that much overlap is allowed."""
        keys = [k for k, _ in t.keys]
        for e, other in zip(self.ends, self.tracks):
            if keys[0] > e[1] or keys[-1] < e[0]:
                continue
            theirs = [k for k, _ in other.keys]
            # Only at the ends: one piece starts where the other one finishes.
            at_end = keys[0] > e[0] and keys[-1] > e[1] and sum(k >= keys[0] for k in theirs) <= 2 and \
                sum(k <= e[1] for k in keys) <= 2
            at_start = keys[0] < e[0] and keys[-1] < e[1] and sum(k <= keys[-1] for k in theirs) <= 2 and \
                sum(k >= e[0] for k in keys) <= 2
            if not (at_end or at_start):
                return False
        return True

    def add(self, t: Track, dets, cam) -> None:
        self.tracks.append(t)
        (k0, i0), (k1, i1) = t.keys[0], t.keys[-1]
        self.ends.append((k0, k1, dets[k0][i0]["box"], dets[k1][i1]["box"]))
        self.numbers.update(t.number)
        self.teams.update(t.team)


def _cost(t: Track, s: _Slot, by_number: dict, dets, cam, fps) -> float:
    team = _top(t.team)
    slot_team = s.team or _top(s.teams)
    if team and slot_team and team != slot_team:
        return math.inf
    c = 0.0
    num, _ = _number(t)
    known = s.number or (_top(s.numbers) if sum(s.numbers.values()) >= 2 else "")
    if num and known:
        c += -1.5 if num == known else 1.5
    elif num and (team, num) in by_number:
        c += 1.0  # the number of another player
    if t.ids:
        c -= 0.8 * t.ids[s.id] / sum(t.ids.values())
    (k0, i0), (k1, i1) = t.keys[0], t.keys[-1]
    near = [e for e in s.ends if e[1] < k0]
    after = [e for e in s.ends if e[0] > k1]
    links = []
    if near:  # where he was last seen, and where this fragment starts
        e = max(near, key=lambda e: e[1])
        links.append((e[1], e[3], k0, dets[k0][i0]["box"]))
    if after:
        e = min(after, key=lambda e: e[0])
        links.append((k1, dets[k1][i1]["box"], e[0], e[2]))
    for a, box_a, b, box_b in links:
        if not cam.same_segment(a, b):
            continue
        M = cam.between(a, b)
        moved = [*warp(M, *box_a[:2]), *warp(M, *box_a[2:])]
        gap = (b - a) / fps
        # A player can cover a few body heights a second; a long absence says little.
        far = _distance(moved, box_b) / (0.8 + 2.5 * gap)
        c += (0.9 if gap < 6 else 0.4) * (min(far, 1.5) - 0.5)
    return c


def repair_runs(keyframes: list[int], dets: dict[int, list[dict]], cam: CameraTrack, fps: float,
                height: float) -> list[dict]:
    """Now and then a reply places every box of its images in a wrong frame of
    reference (stretched or shifted): those keyframes agree with each other but not
    with the ones around them, and every player track breaks there. Find such runs
    and map their boxes back with the stretch and shift that makes them agree.
    Returns what was changed, for the log."""
    keys = [k for k in keyframes if k in dets]
    agree = [_agreement([d["box"] for d in dets[a]], [d["box"] for d in dets[b]], cam, a, b, fps)
             for a, b in zip(keys, keys[1:])]
    cuts = [i + 1 for i, m in enumerate(agree) if m is not None and m < 0.25]
    runs = list(zip([0] + cuts, cuts + [len(keys)]))
    out = []
    for r, (i, j) in enumerate(runs):
        sides = []
        if r > 0:
            sides.append((keys[i - 1], keys[i]))
        if r < len(runs) - 1:
            sides.append((keys[j], keys[j - 1]))
        longer = [b - a for a, b in runs[max(0, r - 1):r] + runs[r + 1:r + 2]]
        if not sides or j - i > 12 or any(j - i >= n for n in longer):
            continue  # the odd one out is the short run between longer ones
        fit = _fit_frame(sides, dets, cam, height)
        if fit is None:
            continue
        ax, bx, ay, by = fit
        for k in keys[i:j]:
            for d in dets[k]:
                x1, y1, x2, y2 = d["box"]
                d["box"] = [round(ax * x1 + bx, 1), round(ay * y1 + by, 1), round(ax * x2 + bx, 1),
                            round(ay * y2 + by, 1)]
        out.append({"from": round(keys[i] / fps, 2), "to": round(keys[j - 1] / fps, 2),
                    "map": [round(v, 3) for v in fit]})
    return out


def _moved(cam: CameraTrack, a: int, b: int, box) -> list[float]:
    M = cam.between(a, b)
    return [*warp(M, *box[:2]), *warp(M, *box[2:])]


def _matches(A: list, B: list, limit: float = 0.6) -> list[tuple[int, int]]:
    pairs = sorted((_distance(x, y), i, j) for i, x in enumerate(A) for j, y in enumerate(B))
    ui, uj, out = set(), set(), []
    for c, i, j in pairs:
        if c >= limit:
            break
        if i not in ui and j not in uj:
            ui.add(i)
            uj.add(j)
            out.append((i, j))
    return out


def _agreement(A, B, cam, a, b, fps) -> float | None:
    """Share of boxes found again in the next keyframe, or None when that cannot say much."""
    if len(A) < 3 or len(B) < 3 or not cam.same_segment(a, b) or (b - a) / fps > 1.0:
        return None
    return len(_matches([_moved(cam, a, b, x) for x in A], B)) / min(len(A), len(B))


def _fit_frame(sides, dets, cam, height):
    """x' = ax x + bx, y' = ay y + by that brings a run's boxes onto its neighbours',
    or None when no such mapping makes them agree. Boxes cut by the bottom of the
    frame are left out: where the feet are is not known."""
    pairs = []  # (boxes of the run, the neighbour's boxes moved into that keyframe)
    for ref, k in sides:
        run = [d["box"] for d in dets[k] if d["box"][3] < height - 2]
        other = [_moved(cam, ref, k, d["box"]) for d in dets[ref]]
        if len(run) < 3 or len(other) < 3:
            return None
        pairs.append((run, other))

    def score(m):
        ax, bx, ay, by = m
        found = []
        for run, other in pairs:
            mapped = [[ax * x1 + bx, ay * y1 + by, ax * x2 + bx, ay * y2 + by] for x1, y1, x2, y2 in run]
            found.append([(run[i], other[j]) for i, j in _matches(mapped, other)])
        return found

    best, best_n = None, -1
    for run, other in pairs:
        for b in run:
            for o in other:
                if b[2] - b[0] < 4 or b[3] - b[1] < 10:
                    continue
                ax, ay = (o[2] - o[0]) / (b[2] - b[0]), (o[3] - o[1]) / (b[3] - b[1])
                if not (0.4 < ax < 2.5 and 0.4 < ay < 2.5):
                    continue
                m = (ax, o[0] - ax * b[0], ay, o[1] - ay * b[1])
                n = sum(len(f) for f in score(m))
                if n > best_n:
                    best, best_n = m, n
    if best is None:
        return None
    for _ in range(2):  # least squares on the boxes that agree
        found = [p for f in score(best) for p in f]
        if len(found) < 3:
            return None
        xs = np.array([[b[c], o[c]] for b, o in found for c in (0, 2)])
        ys = np.array([[b[c], o[c]] for b, o in found for c in (1, 3)])
        ax, bx = np.polyfit(xs[:, 0], xs[:, 1], 1)
        ay, by = np.polyfit(ys[:, 0], ys[:, 1], 1)
        best = (float(ax), float(bx), float(ay), float(by))
    for (run, other), f in zip(pairs, score(best)):
        if len(f) < max(3, 0.6 * min(len(run), len(other))):
            return None
    if not (0.4 < best[0] < 2.5 and 0.4 < best[2] < 2.5):
        return None
    return best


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
