# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Derives everything the UI shows from raw results plus the user's corrections.
No inference happens here, so edits take effect at once and cost nothing."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import grading, shots, stats, tracking
from .court import SPECS, Camera, ground_homography, landmarks, rim_position, solve_camera, to_court
from .motion import CameraTrack, Flight, warp


@dataclass
class Raw:
    """What the pipeline collected. Frame numbers are those of the proxy video."""
    width: int
    height: int
    fps: float
    start: int
    end: int
    cam: CameraTrack
    setup: dict
    keyframes: list[int]
    dets: dict[int, list[dict]]
    balls: dict[int, dict]
    flow: dict[int, list[list]]
    flights: list[Flight]
    verdicts: dict[str, dict]
    events: list[dict]
    # Parts the model could not do even after asking again: {stage, from, to (s), error, key}
    gaps: list[dict] = field(default_factory=list)


class Calibration:
    """Court position of image points, per camera segment."""

    def __init__(self, edits: dict, raw: Raw):
        cal = edits.get("calibration") or {}
        self.spec = SPECS[cal.get("court") or raw.setup.get("court_type") or "fiba"]
        self.cam, self.raw = raw.cam, raw
        self.rims = cal["rims"] if "rims" in cal else raw.setup.get("rim_points", [])
        self.points = cal["points"] if "points" in cal else raw.setup.get("court_points", [])
        self.manual = "points" in cal
        self.problems: list[str] = []
        self.base: dict[int, tuple[int, Camera]] = {}
        self.dropped: list[str] = []
        self._H: dict[int, np.ndarray | None] = {}
        known = landmarks(self.spec)
        groups: dict[int, list] = {}
        for p in self.points:
            if p["name"] in known and raw.cam.has(p["frame"]):
                groups.setdefault(int(raw.cam.segment[p["frame"] - raw.cam.start]), []).append(p)
        for seg, pts in groups.items():
            ref = pts[0]["frame"]
            obs = {}
            for p in pts:
                obs[p["name"]] = warp(raw.cam.between(p["frame"], ref), p["x"], p["y"])
            for r in shots.rim_at(self.rims, raw.cam, ref):
                obs[f"{r['side']}_rim_center"] = (r["x"], r["y"])
            limit = 0.012 * raw.width
            names = list(obs)
            best = solve_camera([(known[n], obs[n]) for n in names], raw.width, raw.height)
            # A model can misplace a landmark: drop the one whose removal helps most.
            while not self.manual and best and best.error_px > limit and len(names) > 5:
                trials = []
                for n in names:
                    rest = [m for m in names if m != n]
                    c = solve_camera([(known[m], obs[m]) for m in rest], raw.width, raw.height)
                    if c:
                        trials.append((c.error_px, n, c))
                if not trials:
                    break
                _, worst, best = min(trials, key=lambda t: t[0])
                names.remove(worst)
                self.dropped.append(worst)
            if best and best.error_px <= 0.03 * raw.width:
                trouble = self._doubts(len(names), seg, ref, best)
                self.problems += trouble
                if self.manual or not trouble:
                    self.base[seg] = (ref, best)
        self.rim_doubt = None if "rims" in cal else shots.rim_doubt(
            rim_hint(raw), self.rims, raw.flights, raw.cam, raw.fps)
        check = raw.setup.get("rim_check") or {}
        self.rim_corrected = bool(check.get("corrected")) and "rims" not in cal

    def _doubts(self, n_points: int, seg: int, ref: int, camera: Camera) -> list[str]:
        """Reasons a court fit cannot be right, though it matches the points it was given."""
        out = []
        if not self.manual and n_points < 5:
            # Four points fit some camera almost exactly whether or not they are right.
            out.append(f"only {n_points} court points were read, too few to check each other")
        heights = self._player_heights(seg, ref, camera)
        if len(heights) >= 5:
            tall = float(np.median(heights))
            if not 1.3 < tall < 2.5:
                out.append(f"players would be {tall:.1f} m tall on this court")
        return out

    def _player_heights(self, seg: int, ref: int, camera: Camera) -> list[float]:
        """Height in metres that puts each player box top above its feet."""
        raw, out = self.raw, []
        for k in raw.keyframes:
            if not raw.cam.has(k) or int(raw.cam.segment[k - raw.cam.start]) != seg:
                continue
            P = raw.cam.between(ref, k) @ camera.P
            H = ground_homography(P)
            for d in raw.dets.get(k, []):
                x1, y1, x2, y2 = d["box"]
                if y1 < 3 or y2 > raw.height - 3:
                    continue
                feet = to_court(H, (x1 + x2) / 2, y2)
                if feet is None:
                    continue
                base, up = P @ np.array([*feet, 0, 1.0]), P[:, 2]
                den = up[1] - y1 * up[2]
                if abs(den) > 1e-12:
                    out.append(float((y1 * base[2] - base[1]) / den))
        return out

    @property
    def ok(self) -> bool:
        return bool(self.base)

    def camera_at(self, n: int) -> np.ndarray | None:
        if not self.cam.has(n):
            return None
        found = self.base.get(int(self.cam.segment[n - self.cam.start]))
        if not found:
            return None
        ref, camera = found
        return self.cam.between(ref, n) @ camera.P

    def court(self, n: int, u: float, v: float) -> tuple[float, float] | None:
        key = -1 if self.cam.static else n
        if key not in self._H:
            P = self.camera_at(n)
            self._H[key] = None if P is None else ground_homography(P)
        H = self._H[key]
        if H is None:
            return None
        p = to_court(H, u, v)
        if p is None or not (-4 < p[0] < self.spec.length + 4 and -4 < p[1] < self.spec.width + 4):
            return None
        return p

    def describe(self) -> dict:
        err = max((c.error_px for _, c in self.base.values()), default=None)
        quality = None
        if err is not None:
            share = err / self.raw.width
            quality = "good" if share < 0.006 else "fair" if share < 0.015 else "rough"
        names = {p["name"] for p in self.points}
        return {"court": self.spec.key, "ok": self.ok, "quality": quality,
                "error_px": None if err is None else round(err, 1), "points": self.points, "rims": self.rims,
                "static": self.cam.static, "dropped": self.dropped, "manual": self.manual, "n_points": len(names),
                "segments": int(self.cam.segment.max()) + 1, "calibrated_segments": len(self.base),
                "problems": self.problems, "rim_doubt": self.rim_doubt, "rim_corrected": self.rim_corrected}

    def grid(self, n: int) -> list[list[list[float]]]:
        """Court lines projected into frame n, to check the calibration by eye."""
        P = self.camera_at(n)
        if P is None:
            return []
        out = []
        for line in court_lines(self.spec):
            run = []
            for x, y in line:
                q = P @ np.array([x, y, 0, 1.0])
                if q[2] > 1e-6:
                    u, v = q[0] / q[2], q[1] / q[2]
                    if abs(u) < 4 * self.raw.width and abs(v) < 4 * self.raw.height:
                        run.append([round(float(u), 1), round(float(v), 1)])
                        continue
                if len(run) > 1:
                    out.append(run)
                run = []
            if len(run) > 1:
                out.append(run)
        return out


def court_lines(s) -> list[list[tuple[float, float]]]:
    def seg(a, b, n=24):
        return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]

    def arc(cx, cy, r, a0, a1, n=40):
        return [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.linspace(a0, a1, n)]

    L, W, c, k = s.length, s.width, s.width / 2, s.key_width / 2
    out = [seg((0, 0), (L, 0), 60), seg((0, W), (L, W), 60), seg((0, 0), (0, W)), seg((L, 0), (L, W)),
           seg((L / 2, 0), (L / 2, W)), arc(L / 2, c, s.circle, 0, 2 * np.pi)]
    half_angle = np.arcsin(min(1, (c - s.three_side) / s.three_radius))
    cx = s.rim_x + s.three_radius * np.cos(half_angle)
    half = [seg((0, c - k), (s.key_length, c - k)), seg((0, c + k), (s.key_length, c + k)),
            seg((s.key_length, c - k), (s.key_length, c + k)),
            arc(s.key_length, c, s.circle, -np.pi / 2, np.pi / 2),
            arc(s.rim_x, c, s.three_radius, -half_angle, half_angle),
            seg((0, s.three_side), (cx, s.three_side)), seg((0, W - s.three_side), (cx, W - s.three_side)),
            arc(s.rim_x, c, s.restricted, -np.pi / 2, np.pi / 2)]
    return out + half + [[(L - x, y) for x, y in line] for line in half]


class Scene:
    """Players, positions and shot attempts: everything before statistics."""

    def __init__(self, raw: Raw, edits: dict):
        self.raw, self.edits, self.cal = raw, edits, Calibration(edits, raw)
        tracks = tracking.link(raw.keyframes, raw.dets, raw.flow, raw.cam, raw.fps)
        self.players = self._apply_player_edits(tracking.identify(tracks, raw.setup.get("players", []), raw.dets, raw.cam, raw.fps))
        self.owner = {key: p["id"] for p in self.players for t in p["tracks"] for key in t.keys}
        self.boxes = {p["id"]: tracking.densify(p["tracks"], raw.dets, raw.flow, raw.cam, raw.fps)
                      for p in self.players}
        self.positions = {pid: self._court_path(b) for pid, b in self.boxes.items()}
        self.holder = {}
        for k in raw.keyframes:
            for i, d in enumerate(raw.dets.get(k, [])):
                if d["has_ball"] and (k, i) in self.owner:
                    self.holder[k] = self.owner[(k, i)]
        self.attempts = self._attempts()

    def _apply_player_edits(self, players: list[dict]) -> list[dict]:
        edits = self.edits.get("players") or {}
        by_id = {p["id"]: p for p in players}
        for pid, e in edits.items():
            p = by_id.get(pid)
            if p:
                p.update({k: e[k] for k in ("name", "number", "team") if k in e})
        for pid, e in edits.items():
            target, seen = e.get("merge_into"), {pid}
            while target and target not in seen and (edits.get(target) or {}).get("merge_into"):
                seen.add(target)
                target = edits[target]["merge_into"]
            if target in by_id and pid in by_id and target not in seen:
                src, dst = by_id.pop(pid), by_id[target]
                taken = {k for t in dst["tracks"] for k, _ in t.keys}
                dst["tracks"] += [t for t in src["tracks"] if not taken & {k for k, _ in t.keys}]
                dst.setdefault("merged", []).append(pid)
        return [p for p in by_id.values() if not (edits.get(p["id"]) or {}).get("hidden")]

    def _court_path(self, boxes: dict[int, list[float]]) -> dict[int, tuple[float, float]]:
        pts = {}
        for n, (x1, _, x2, y2) in sorted(boxes.items()):
            if y2 >= self.raw.height - 4:  # feet cut off by the frame edge
                continue
            if p := self.cal.court(n, (x1 + x2) / 2, y2):
                pts[n] = p
        return smooth(pts, self.raw.fps)

    def position_near(self, pid: str, n: int, reach: float = 0.4) -> tuple[float, float] | None:
        path = self.positions.get(pid) or {}
        for d in range(int(reach * self.raw.fps) + 1):
            for q in (n - d, n + d):
                if q in path:
                    return path[q]
        return None

    def _attempts(self) -> list[dict]:
        r, out = self.raw, []
        for a in shots.find_attempts(r.flights, self.cal.rims, r.cam, r.fps):
            shots.assign_shooter(a, r.keyframes, r.dets, self.owner, self.boxes, r.flights, r.cam, r.fps)
            a["key"] = f"{a['side']}@{a['frame'] / r.fps:.1f}"
            out.append(a)
        return out


def smooth(pts: dict[int, tuple[float, float]], fps: float) -> dict[int, tuple[float, float]]:
    """Gaussian smoothing (0.2 s) within unbroken runs."""
    if not pts:
        return {}
    frames = np.array(sorted(pts))
    xy = np.array([pts[n] for n in frames])
    radius, sigma = int(0.5 * fps), 0.2 * fps
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    out = {}
    for run in np.split(np.arange(len(frames)), np.where(np.diff(frames) > 1)[0] + 1):
        weight = np.convolve(np.ones(len(run)), kernel, "full")[radius:radius + len(run)]
        cols = [np.convolve(xy[run, c], kernel, "full")[radius:radius + len(run)] / weight for c in (0, 1)]
        for n, x, y in zip(frames[run], *cols):
            out[int(n)] = (float(x), float(y))
    return out


def ball_path(scene: Scene) -> dict[int, tuple[float, float]]:
    raw, path = scene.raw, {}
    for a, b in zip(raw.keyframes, raw.keyframes[1:]):
        ba, bb = raw.balls.get(a), raw.balls.get(b)
        if ba:
            path[a] = (ba["x"], ba["y"])
        pid = scene.holder.get(a)
        if not (ba and bb and raw.cam.same_segment(a, b)) or (b - a) / raw.fps > 0.8:
            continue
        boxes = scene.boxes.get(pid, {}) if pid and scene.holder.get(b) == pid else {}
        if a in boxes and b in boxes:  # held: keep the ball's place relative to the player
            oa = (ba["x"] - boxes[a][0], ba["y"] - boxes[a][1])
            ob = (bb["x"] - boxes[b][0], bb["y"] - boxes[b][1])
            for n in range(a + 1, b):
                if n in boxes:
                    w = (n - a) / (b - a)
                    path[n] = (boxes[n][0] + (1 - w) * oa[0] + w * ob[0], boxes[n][1] + (1 - w) * oa[1] + w * ob[1])
    if raw.keyframes and (last := raw.balls.get(raw.keyframes[-1])):
        path[raw.keyframes[-1]] = (last["x"], last["y"])
    for f in raw.flights:
        for (n, p), (m, q) in zip(zip(f.frames, f.xy), list(zip(f.frames, f.xy))[1:] or [(f.frames[-1], f.xy[-1])]):
            for s in range(n, m):
                w = (s - n) / (m - n)
                path[s] = (p[0] + w * (q[0] - p[0]), p[1] + w * (q[1] - p[1]))
        path[f.frames[-1]] = f.xy[-1]
    return path


_hints: dict[int, dict | None] = {}


def rim_hint(raw: Raw) -> dict | None:
    """Saved by the pipeline; worked out once for videos analysed before it was."""
    check = raw.setup.get("rim_check")
    if check is not None:
        return check.get("hint")
    if id(raw) not in _hints:
        rims = raw.setup.get("rim_points", [])
        w = float(np.median([r["w"] for r in rims])) if rims else \
            2.2 * float(np.median([f.diameter for f in raw.flights])) if raw.flights else 0
        _hints.clear()
        _hints[id(raw)] = shots.rim_from_flights(raw.flights, raw.cam, raw.fps, w, raw.width)
    return _hints[id(raw)]


def build(raw: Raw, edits: dict) -> dict:
    scene = Scene(raw, edits)
    fps, t = raw.fps, lambda n: round(n / raw.fps, 2)
    shot_list, event_list = stats.collect(scene)
    unchecked = {g.get("key") for g in raw.gaps if g["stage"] == "shot"}
    for s in shot_list:
        s["unchecked"] = s["key"] in unchecked
    by_player = stats.player_stats(scene, shot_list, event_list)
    solo = raw.setup.get("scene") == "solo_shooting" or len(scene.players) <= 1
    players = []
    for p in scene.players:
        s = by_player[p["id"]]
        frames = sorted(scene.boxes[p["id"]])
        players.append({
            "id": p["id"], "team": p["team"], "number": p["number"], "name": p["name"],
            "description": p["description"], "merged": p.get("merged", []), "stats": s,
            "grade": grading.grade(s, solo),
            "frames": frames,
            "boxes": [[round(v) for v in scene.boxes[p["id"]][n]] for n in frames],
            "court": [None if n not in scene.positions[p["id"]] else
                      [round(v, 2) for v in scene.positions[p["id"]][n]] for n in frames],
        })
    ball = ball_path(scene)
    bf = sorted(ball)
    spec = scene.cal.spec
    return {
        "fps": fps, "width": raw.width, "height": raw.height, "start": t(raw.start), "end": t(raw.end),
        "scene": raw.setup.get("scene", ""), "summary": raw.setup.get("summary", ""), "solo": solo,
        "teams": raw.setup.get("teams", []), "players": players, "shots": shot_list, "events": event_list,
        "team_stats": {} if solo else stats.team_stats(players, shot_list, event_list),
        "ball": {"frames": bf, "xy": [[round(v) for v in ball[n]] for n in bf]},
        "holder": [[t(k), pid] for k, pid in sorted(scene.holder.items())],
        "calibration": scene.cal.describe(),
        "gaps": raw.gaps,
        "court": {"length": spec.length, "width": spec.width, "name": spec.name,
                  "lines": [[[round(float(x), 2), round(float(y), 2)] for x, y in l] for l in court_lines(spec)],
                  "rims": {s: rim_position(spec, s) for s in ("left", "right")}},
        "sample_interval": round((raw.keyframes[1] - raw.keyframes[0]) / fps, 3) if len(raw.keyframes) > 1 else None,
    }
