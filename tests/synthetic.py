# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""A rendered 2-on-2 game whose every number is known, and an oracle that answers
the app's prompts from that truth, the way a perfect model would."""
from __future__ import annotations

import math
import re

import cv2
import numpy as np

from bball_ainalyst.analysis import court_lines
from bball_ainalyst.court import RIM_HEIGHT, SPECS, landmarks

FPS, W, H, SECONDS = 30, 1280, 720, 26
SPEC = SPECS["fiba"]
RIM = np.array([SPEC.rim_x, SPEC.width / 2])
TEAM = {"P1": "A", "P2": "A", "P3": "B", "P4": "B"}
COLOR = {"P1": (235, 235, 235), "P2": (215, 225, 240), "P3": (170, 60, 30), "P4": (140, 50, 60)}
NUMBER = {"P1": "7", "P2": "23", "P3": "4", "P4": "11"}

# time: position waypoints; straight lines between them
PATHS = {
    "P1": [(0, 10, 7), (3, 8, 9.5), (6, 6, 10), (12, 4, 11), (26, 9, 10)],
    "P2": [(0, 11, 2.5), (3, 9.2, 4), (6, 9.2, 4), (12, 8, 3), (18, 6, 4.5), (20, 6, 4.5), (26, 10, 3)],
    "P3": [(0, 7, 8), (4, 6, 8), (9, 5.2, 9), (12, 5.2, 9), (18, 8, 9), (26, 12, 8)],
    "P4": [(0, 8, 4.5), (4, 7.6, 4.7), (9, 5, 6), (18, 4.5, 5), (26, 11, 5)],
}
# release time, shooter, release angle, result
SHOTS = [(5.0, "P2", 52, "made"), (11.0, "P3", 50, "missed"), (19.0, "P2", 55, "made")]
HOLDS = [(0, 3.0, "P1"), (3.4, 5.0, "P2"), (8.0, 11.0, "P3"), (14.5, 16.0, "P1"), (16.4, 19.0, "P2"), (22, 26, "P4")]
RELEASE_Z = 2.2


def where(pid, t):
    p = PATHS[pid]
    for (a, ax, ay), (b, bx, by) in zip(p, p[1:]):
        if a <= t <= b:
            w = (t - a) / (b - a)
            return np.array([ax + w * (bx - ax), ay + w * (by - ay)])
    return np.array(p[-1][1:])


def arc(t0, pid, angle, result):
    """Launch that passes through the rim at the given release angle."""
    start = where(pid, t0)
    d = np.linalg.norm(RIM - start)
    th = math.radians(angle)
    v = math.sqrt(9.81 * d * d / (2 * math.cos(th) ** 2 * (d * math.tan(th) - (RIM_HEIGHT - RELEASE_Z))))
    return start, (RIM - start) / d, v * math.cos(th), v * math.sin(th), d / (v * math.cos(th))


def ball(t):
    """(x, y, z) of the ball."""
    for a, b, pid in HOLDS:
        if a <= t <= b:
            x, y = where(pid, t)
            return np.array([x - 0.35, y - 0.1, 1.2 + (0.9 if b - t < 0.3 else 0) * (1 - (b - t) / 0.3)])
    for t0, pid, angle, result in SHOTS:
        start, u, vs, vz, T = arc(t0, pid, angle, result)
        s = t - t0
        if 0 <= s <= T:
            return np.array([*(start + u * vs * s), RELEASE_Z + vz * s - 4.905 * s * s])
        s -= T
        if 0 <= s <= 2.4:
            if result == "made":  # drops through the net, then bounces
                fall = math.sqrt(2 * RIM_HEIGHT / 9.81)
                if s < fall:
                    return np.array([*(RIM + u * 0.2 * s), RIM_HEIGHT - 4.905 * s * s])
                k = s - fall
                return np.array([*(RIM + u * 0.2 * s), max(0.12, 5 * k - 4.905 * k * k)])
            return np.array([*(RIM + np.array([1.6, 1.2]) * s), max(0.12, RIM_HEIGHT + 0.2 + 3 * s - 4.905 * s * s)])
    for (a, b, p), (c, d, q) in zip(HOLDS, HOLDS[1:]):
        if b < t < c:
            w = (t - b) / (c - b)
            x, y = (1 - w) * where(p, b) + w * where(q, c)
            return np.array([x, y, 1.4])
    return None


def camera(t, pan):
    f = 900.0
    eye = np.array([11.0, -9.0, 5.5])
    look = np.array([7.5 + (1.2 * math.sin(t * 0.5) if pan else 0), 7.0, 1.6])
    z = (look - eye) / np.linalg.norm(look - eye)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]) @ np.c_[R, -R @ eye]


def project(P, xyz):
    q = P @ np.array([*xyz, 1.0])
    return q[:2] / q[2], q[2]


def box(pid, t, pan):
    P, (x, y) = camera(t, pan), where(pid, t)
    foot, depth = project(P, (x, y, 0))
    head, _ = project(P, (x, y, 1.9))
    half = 0.28 * 900 / depth
    return [foot[0] - half, head[1], foot[0] + half, foot[1]]


def rim_box(t, pan):
    P = camera(t, pan)
    pts = np.array([project(P, (RIM[0] + .225 * math.cos(a), RIM[1] + .225 * math.sin(a), RIM_HEIGHT))[0]
                    for a in np.linspace(0, 2 * math.pi, 24)])
    return [*pts.min(0), *pts.max(0)]


def render(path, pan=False):
    rng = np.random.default_rng(1)
    wall = cv2.resize(rng.integers(70, 130, (24, 60, 3), np.uint8), (1800, 500), interpolation=cv2.INTER_NEAREST)
    wall_xyz = np.float32([[-4, 18, 9], [26, 18, 9], [26, 18, 0], [-4, 18, 0]])
    shirts = {p: cv2.resize(rng.integers(0, 60, (16, 6, 3), np.uint8), (60, 190), interpolation=cv2.INTER_NEAREST)
              for p in PATHS}
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert out.isOpened()
    for n in range(SECONDS * FPS):
        t, P = n / FPS, camera(n / FPS, pan)
        img = np.full((H, W, 3), (95, 135, 175), np.uint8)
        dst = np.float32([project(P, p)[0] for p in wall_xyz])
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [1800, 0], [1800, 500], [0, 500]]), dst)
        cv2.warpPerspective(wall, M, (W, H), img, borderMode=cv2.BORDER_TRANSPARENT)
        for line in court_lines(SPEC):
            pts = [project(P, (x, y, 0)) for x, y in line]
            for (a, da), (b, db) in zip(pts, pts[1:]):
                if da > .5 and db > .5 and max(map(abs, [*a, *b])) < 5000:
                    cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (245, 245, 245), 2, cv2.LINE_AA)
        board = [project(P, (1.2, 7.5 + dy, z))[0] for dy, z in ((-.9, 2.9), (.9, 2.9), (.9, 3.95), (-.9, 3.95))]
        cv2.fillPoly(img, [np.int32(board)], (225, 225, 225))
        x1, y1, x2, y2 = rim_box(t, pan)
        cv2.ellipse(img, (int((x1 + x2) / 2), int((y1 + y2) / 2)), (int((x2 - x1) / 2), int((y2 - y1) / 2)), 0, 0, 360,
                    (40, 80, 230), 2, cv2.LINE_AA)
        for pid in sorted(PATHS, key=lambda p: -where(p, t)[1]):
            x1, y1, x2, y2 = map(int, box(pid, t, pan))
            tex = cv2.resize(shirts[pid], (max(2, x2 - x1), max(2, y2 - y1)))
            X1, Y1, X2, Y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            if X2 > X1 and Y2 > Y1:
                img[Y1:Y2, X1:X2] = cv2.add(np.full((Y2 - Y1, X2 - X1, 3), COLOR[pid], np.uint8) // 5 * 4,
                                            tex[Y1 - y1:Y2 - y1, X1 - x1:X2 - x1])
        if (b := ball(t)) is not None:
            c, depth = project(P, b)
            cv2.circle(img, tuple(map(int, c)), max(3, int(.12 * 900 / depth)), (30, 95, 215), -1, cv2.LINE_AA)
        out.write(img)
    out.release()


def holder(t):
    return next((p for a, b, p in HOLDS if a <= t <= b), None)


class Oracle:
    def __init__(self, pan=False, coords="pixel", noise=0.0, rim_shift=(0, 0), closeup=True):
        self.pan, self.coords, self.noise, self.requests = pan, coords, noise, []
        self.rim_shift, self.closeup = rim_shift, closeup  # a model that misplaces the rim, and its close-up view

    def answer(self, stage, prompt, images, labels):
        """images: decoded frames; labels: the text before each one."""
        self.requests.append(stage)
        times = [float(re.search(r"t=([\d.]+)s", s)[1]) for s in labels]
        return getattr(self, stage)(prompt, images, times, labels)

    def _xy(self, img, x, y):
        if self.coords == "norm1000":
            return [x / W * 1000, y / H * 1000]
        return [x / W * img.shape[1], y / H * img.shape[0]]

    def _box(self, img, b):
        # Repeatable error per box, in pixels of the original frame
        b = np.array(b) + np.random.default_rng(int(abs(sum(b)) * 100)).normal(0, self.noise, 4)
        return [*self._xy(img, b[0], b[1]), *self._xy(img, b[2], b[3])]

    def setup(self, prompt, images, times, labels):
        rims, marks, P0 = [], [], landmarks(SPEC)
        for i, (img, t) in enumerate(zip(images, times), 1):
            dx, dy = self.rim_shift
            b = rim_box(t, self.pan)
            rims.append({"image": i, "side": "left", "box": self._box(img, [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy])})
            for name in ("left_key_baseline_far", "left_freethrow_line_near", "left_freethrow_line_far",
                         "left_three_point_top", "left_freethrow_circle_top", "left_corner_far"):
                (x, y), _ = project(camera(t, self.pan), P0[name])
                if 0 < x < W and 0 < y < H:
                    x, y = self._xy(img, x, y)
                    marks.append({"image": i, "name": name, "x": x, "y": y})
        return {"scene": "scrimmage", "court_type": "fiba", "summary": "Two on two.", "rims": rims, "landmarks": marks,
                "teams": [{"id": "A", "name": "White", "jersey": "white", "color_hex": "#ffffff"},
                          {"id": "B", "name": "Blue", "jersey": "blue", "color_hex": "#1e3caa"}],
                "players": [{"id": p, "team": TEAM[p], "number": NUMBER[p], "name": "", "description": p} for p in PATHS]}

    def track(self, prompt, images, times, labels):
        frames = []
        for i, (img, t) in enumerate(zip(images, times), 1):
            players = []
            for j, p in enumerate(PATHS):
                b = box(p, t, self.pan)
                if b[2] < 0 or b[0] > W:
                    continue
                players.append({"id": p if (i + j) % 3 else "", "team": TEAM[p], "number": NUMBER[p] if i == 1 else "",
                                "box": self._box(img, b), "has_ball": holder(t) == p, "action": "moving"})
            b = ball(t)
            x, y = self._xy(img, *project(camera(t, self.pan), b)[0]) if b is not None else (0, 0)
            frames.append({"image": i, "players": players, "ball": {"visible": b is not None, "x": x, "y": y}})
        return {"frames": frames}

    def shot(self, prompt, images, times, labels):
        rim_t = np.mean([t for t, s in zip(times, labels) if s.startswith("Rim")])
        t0, _, _, result = min(SHOTS, key=lambda s: abs(s[0] + 1.2 - rim_t))
        return {"is_shot": True, "result": result, "evidence": "seen", "shot_type": "jump_shot", "contest": "open",
                "form_issues": ["none_visible"], "form_note": ""}

    def events(self, prompt, images, times, labels):
        all_events = [(3.0, "pass", "P1", "P2"), (13.8, "rebound_defensive", "P1", ""), (16.0, "pass", "P1", "P2"),
                      (21.5, "turnover", "P2", "")]
        return {"events": [{"time": t, "type": k, "player": p, "other_player": q, "points": 0, "title": k,
                            "detail": "", "severity": "low"} for t, k, p, q in all_events if times[0] <= t < times[0] + 8]}

    def rim(self, prompt, images, times, labels):
        out = []
        for i, (img, t, label) in enumerate(zip(images, times, labels), 1):
            x1, x2, y1, y2 = map(int, re.search(r"x (\d+)-(\d+), y (\d+)-(\d+)", label).groups())
            b = rim_box(t, self.pan)
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            seen = bool(self.closeup and x1 < cx < x2 and y1 < cy < y2)
            h, w = img.shape[:2]
            k = (1000 / w, 1000 / h) if self.coords == "norm1000" else (1, 1)
            box = [float(v) for v in ((b[0] - x1) / (x2 - x1) * w * k[0], (b[1] - y1) / (y2 - y1) * h * k[1],
                   (b[2] - x1) / (x2 - x1) * w * k[0], (b[3] - y1) / (y2 - y1) * h * k[1])]
            out.append({"image": i, "ring_visible": seen, "box": box if seen else []})
        return {"closeups": out}

    def report(self, prompt, images, times, labels):
        return {"headline": "Good", "summary": "Two good shots <b>from range</b>.",
                "strengths": [{"title": "Shooting", "detail": "Made both shots, at 5.0 s and 19.0 s."}],
                "improvements": [{"title": "Ball security", "detail": "One turnover.", "drill": "Two-ball dribbling, 3 x 1 minute."}],
                "caveats": "A short clip."}
