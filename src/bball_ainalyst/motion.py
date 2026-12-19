# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Local motion maths (plain OpenCV, no model): camera movement, the ball's arcs
between the frames sent for inference, and carrying player boxes across them."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .checkpoints import CHUNK, NoCheckpoints, fingerprint
from .video import read_frames

WORK_EDGE = 1280


@dataclass
class CameraTrack:
    """to_ref[i] maps pixels of frame start+i to its segment's first frame."""
    start: int
    to_ref: np.ndarray  # (n, 3, 3)
    segment: np.ndarray  # (n,)
    static: bool

    def has(self, n: int) -> bool:
        return 0 <= n - self.start < len(self.segment)

    def same_segment(self, a: int, b: int) -> bool:
        return self.has(a) and self.has(b) and self.segment[a - self.start] == self.segment[b - self.start]

    def between(self, a: int, b: int) -> np.ndarray:
        """Homography taking pixels of frame a to frame b."""
        if self.static:
            return np.eye(3)
        return np.linalg.inv(self.to_ref[b - self.start]) @ self.to_ref[a - self.start]


def warp(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    q = H @ np.array([x, y, 1.0])
    return float(q[0] / q[2]), float(q[1] / q[2])


def track_camera(path: Path, start: int, end: int, on_progress=lambda f: None, check=lambda: None,
                 store=None) -> CameraTrack:
    """Each frame is first placed by its movement since the previous one, then
    registered directly against a stored anchor frame, so errors do not add up.
    The state is saved after each piece, so a stopped run continues from there."""
    store = store or NoCheckpoints()
    prev, to_ref, seg, moves = None, [], [], []
    current, segment, scale = np.eye(3), 0, 1.0  # current: small-image pixels -> segment start
    anchors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # image, features, placement
    first = start
    if (s := store.load_arrays("camera")) is not None and int(s["start"]) == start and int(s["next"]) <= end:
        first, to_ref, seg, moves = int(s["next"]), list(s["to_ref"]), list(s["seg"]), list(s["moves"])
        current, segment, scale = s["current"], int(s["segment"]), float(s["scale"])
        prev = s["prev"] if s["prev"].size else None
        cuts = np.cumsum(s["counts"])[:-1]
        anchors = list(zip(s["anchor_images"], np.split(s["anchor_points"], cuts), s["anchor_places"]))

    def save(n):
        store.save_arrays(
            "camera", start=start, next=n, to_ref=np.array(to_ref).reshape(-1, 3, 3), seg=np.array(seg, int),
            moves=np.array(moves, float), current=current, segment=segment, scale=scale,
            prev=prev if prev is not None else np.zeros(0, np.uint8),
            counts=np.array([len(a[1]) for a in anchors], int),
            anchor_images=np.array([a[0] for a in anchors]) if anchors else np.zeros((0, 1, 1), np.uint8),
            anchor_points=np.concatenate([a[1] for a in anchors]) if anchors else np.zeros((0, 1, 2), np.float32),
            anchor_places=np.array([a[2] for a in anchors]) if anchors else np.zeros((0, 3, 3)))

    for n, frame in read_frames(path, first, end):
        if n % 30 == 0:
            check()
            on_progress((n - start) / (end - start))
        if n > first and (n - start) % CHUNK == 0:
            save(n)
        scale = min(1.0, 640 / max(frame.shape[:2]))
        g = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        fresh = prev is None
        if prev is not None:
            H, moved = _step(prev, g)
            if H is None:
                segment, current, anchors, fresh = segment + 1, np.eye(3), [], True
            else:
                moves.append(moved)
                current = current @ np.linalg.inv(H)
                fixed, shift = _register(g, current, anchors)
                if fixed is not None:
                    current = fixed
                fresh = (fixed is None or shift > 0.2 * g.shape[1]) and moved > 0
                current = current / current[2, 2]
        if fresh and len(anchors) < 60:
            pts = cv2.goodFeaturesToTrack(g, 400, 0.01, 8)
            if pts is not None and len(pts) >= 40:
                anchors.append((g, pts, current.copy()))
        S = np.diag([scale, scale, 1.0])
        to_ref.append(np.linalg.inv(S) @ current @ S)
        seg.append(segment)
        prev = g
    save(start + len(seg))
    static = segment == 0 and (not moves or float(np.percentile(moves, 97)) < 0.35)
    if static and to_ref:  # a slow drift of a tripod still counts as movement
        corner = [warp(to_ref[-1], x, 100) for x in (100, 500)]
        static = max(math.hypot(x - u, y - 100) for (x, y), u in zip(corner, (100, 500))) < 6
    return CameraTrack(start, np.array(to_ref), np.array(seg), static)


def _register(g, current, anchors):
    """Place g against the closest anchor. Returns (placement, shift in px) or (None, 0)."""
    h, w = g.shape
    inv = np.linalg.inv(current)
    near = sorted(anchors, key=lambda a: math.dist(warp(inv @ a[2], w / 2, h / 2), (w / 2, h / 2)))
    for image, pts, placed in near[:2]:
        guess = cv2.perspectiveTransform(pts, inv @ placed).astype(np.float32)
        inside = ((guess > 4) & (guess < (w - 4, h - 4))).all(axis=2).ravel()
        if inside.sum() < 30:
            continue
        p, q0 = pts[inside], guess[inside]
        q, ok, _ = cv2.calcOpticalFlowPyrLK(image, g, p, q0.copy(), winSize=(21, 21), maxLevel=1,
                                            flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        good = (ok.ravel() == 1) & (np.linalg.norm((q - q0).reshape(-1, 2), axis=1) < 12)
        if good.sum() < 25:
            continue
        H, inl = cv2.findHomography(p[good], q[good], cv2.RANSAC, 1.0)
        if H is None or inl.sum() < max(20, 0.35 * good.sum()):
            continue
        return placed @ np.linalg.inv(H), math.dist(warp(H, w / 2, h / 2), (w / 2, h / 2))
    return None, 0.0


def _step(a: np.ndarray, b: np.ndarray):
    """(homography a->b, typical shift in px); (None, 0) at a scene cut."""
    ha, hb = (cv2.calcHist([x], [0], None, [32], [0, 256]) / x.size for x in (a, b))
    cut_like = float(np.abs(ha - hb).sum()) > 0.6
    pts = cv2.goodFeaturesToTrack(a, 300, 0.01, 10)
    if pts is None or len(pts) < 12:
        return (None, 0.0) if cut_like else (np.eye(3), 0.0)
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(21, 21), maxLevel=3)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, winSize=(21, 21), maxLevel=3)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((pts - back).reshape(-1, 2), axis=1) < 1.0)
    p, q = pts.reshape(-1, 2)[good], nxt.reshape(-1, 2)[good]
    if len(p) < 12 or len(p) < 0.15 * len(pts):
        return (None, 0.0) if cut_like or len(p) < 0.05 * len(pts) else (np.eye(3), 0.0)
    H, inl = cv2.findHomography(p, q, cv2.RANSAC, 1.5)
    if H is None or inl.sum() < max(10, 0.25 * len(p)):
        return (None, 0.0) if cut_like else (np.eye(3), 0.0)
    return H, float(np.median(np.linalg.norm(p - q, axis=1)[inl.ravel() == 1]))


# --- ball flight -----------------------------------------------------------

@dataclass
class Flight:
    """One free-flight arc: frames, pixel positions and blob diameter."""
    frames: list[int]
    xy: list[tuple[float, float]]
    diameter: float

    def to_dict(self) -> dict:
        return {"frames": self.frames, "xy": [[round(x, 1), round(y, 1)] for x, y in self.xy],
                "diameter": round(self.diameter, 1)}

    @staticmethod
    def from_dict(d: dict) -> "Flight":
        return Flight(d["frames"], [tuple(p) for p in d["xy"]], d["diameter"])


def find_ball_blobs(path: Path, cam: CameraTrack, end: int, fps: float,
                    on_progress=lambda f: None, check=lambda: None, store=None) -> dict[int, list]:
    """Small compact moving blobs per frame as (x, y, diameter), in video pixels."""
    store, start, blobs = store or NoCheckpoints(), cam.start, {}
    for a in range(start, end, CHUNK):
        b = min(end, a + CHUNK)
        name = f"blobs-{a}-{b}-{'static' if cam.static else 'moving'}"
        part = store.load(name)
        if part is None:
            source = _static_masks(path, start, end, a, b) if cam.static else _moving_masks(path, cam, end, fps, a, b)
            part = {n: found for n, found in _blobs(source, start, end, on_progress, check)}
            store.save(name, part)
        blobs.update({int(n): [tuple(f) for f in found] for n, found in part.items()})
    return blobs


def _blobs(source, start, end, on_progress, check):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for n, mask, scale in source:
        if n % 30 == 0:
            check()
            on_progress((n - start) / (end - start))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        found = []
        for (x, y, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
            if 40 < area < 7000 and max(w, h) < 2.2 * min(w, h) and area > 0.45 * w * h:
                found.append((cx / scale, cy / scale, math.sqrt(4 * area / math.pi) / scale))
        if len(found) > 40:  # crowd noise: keep the most ball-like sizes
            med = np.median([f[2] for f in found])
            found = sorted(found, key=lambda f: abs(f[2] - med))[:40]
        yield n, found


def _work(frame):
    scale = min(1.0, WORK_EDGE / max(frame.shape[:2]))
    return (frame if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)), scale


def _static_masks(path, start, end, first, stop):
    """Masks of frames first..stop-1 against a background that is the median of the
    samples from two blocks before to two after. A second reader runs ahead to
    collect those samples, and only the ones still needed are kept, so memory
    does not grow with the length of the video."""
    block = 150
    samples, read_to = {}, start + max(0, (first - start) // block - 2) * block
    ahead = read_frames(path, read_to, end)

    def fill(hi):
        nonlocal read_to
        while read_to < min(hi, end):
            item = next(ahead, None)
            if item is None:
                read_to = end
                return
            n, frame = item
            read_to = n + 1
            if (n - start) % 15 == 0:
                samples[n] = _work(frame)[0]

    bg, bg_block = None, None
    for n, frame in read_frames(path, first, stop):
        img, scale = _work(frame)
        b = (n - start) // block
        if b != bg_block:
            lo, hi = start + (b - 2) * block, start + (b + 3) * block
            fill(hi)
            for k in [k for k in samples if k < lo]:
                del samples[k]
            near = sorted(k for k in samples if lo <= k < hi)
            if len(near) > 25:
                near = [near[i] for i in np.linspace(0, len(near) - 1, 25).astype(int)]
            bg, bg_block = np.median(np.stack([samples[k] for k in near]), 0).astype(np.uint8), b
        yield n, (cv2.absdiff(img, bg).max(2) > 28).astype(np.uint8), scale


def _moving_masks(path, cam, end, fps, first, stop):
    """Three-frame differencing after undoing the camera movement, for frames first..stop-1."""
    gap = max(2, round(fps / 10))
    window = []
    for n, frame in read_frames(path, max(cam.start, first - gap), min(end, stop + gap)):
        img, scale = _work(frame)
        window.append((n, cv2.GaussianBlur(img, (3, 3), 0)))
        if len(window) < 2 * gap + 1:
            continue
        mid, cur = window[gap]
        masks = []
        for other, o in (window[0], window[-1]):
            if not cam.same_segment(mid, other):
                break
            S = np.diag([scale, scale, 1.0])
            H = S @ cam.between(other, mid) @ np.linalg.inv(S)
            size = (cur.shape[1], cur.shape[0])
            aligned = cv2.warpPerspective(o, H, size)
            valid = cv2.warpPerspective(np.full(o.shape[:2], 255, np.uint8), H, size, flags=cv2.INTER_NEAREST)
            diff = cv2.absdiff(cur, aligned).max(2)
            diff[cv2.erode(valid, np.ones((7, 7), np.uint8)) == 0] = 0
            masks.append(diff)
        if len(masks) == 2 and first <= mid < stop:
            yield mid, (np.minimum(*masks) > 30).astype(np.uint8), scale
        window.pop(0)


def find_flights(blobs: dict[int, list], cam: CameraTrack, fps: float, min_points: int = 9) -> list[Flight]:
    """Chains of blobs that fall the way a basketball must.

    A basketball is 0.24 m wide, so its size in pixels gives the local scale, and
    the scale gives how fast it has to accelerate downwards. That test rejects
    nearly everything that is not a ball in flight.
    """
    step = max(2, round(fps / 10))
    unit = 0.5 * 9.81 / fps ** 2 / 0.24  # quadratic coefficient per pixel of diameter
    vmax = 1.3 * 1280 / fps
    frames = sorted(blobs)
    found = []
    for n in frames:
        b1, b2 = blobs.get(n + step, []), blobs.get(n + 2 * step, [])
        if not b1 or not b2 or not cam.same_segment(n, n + 2 * step):
            continue
        M1, M2 = cam.between(n + step, n), cam.between(n + 2 * step, n)
        second = [(*warp(M1, q[0], q[1]), q[2]) for q in b1]
        third = [(*warp(M2, r[0], r[1]), r[2]) for r in b2]
        for p in blobs[n]:
            for q in second:
                if math.hypot(q[0] - p[0], q[1] - p[1]) > vmax * step or not .5 < q[2] / p[2] < 2:
                    continue
                ex = 2 * q[0] - p[0]
                for r in third:
                    d = (p[2] + q[2] + r[2]) / 3
                    ay = (r[1] - 2 * q[1] + p[1]) / (2 * step * step)
                    if abs(r[0] - ex) > 0.35 * d + 2 or not 0.4 < ay / (unit * d) < 2.0:
                        continue
                    chain = _extend(blobs, cam, n, step, p, q, r, unit, fps)
                    if chain and len(chain.frames) >= min_points:
                        found.append(chain)
    found.sort(key=lambda f: -len(f.frames))
    kept, used = [], set()
    for f in found:
        ids = {(n, round(x), round(y)) for n, (x, y) in zip(f.frames, f.xy)}
        if len(ids & used) <= 0.3 * len(ids):
            kept.append(f)
            used |= ids
    return sorted(kept, key=lambda f: f.frames[0])


def _extend(blobs, cam, n0, step, p, q, r, unit, fps) -> Flight | None:
    ts = np.array([0, step, 2 * step], float)
    cx = np.polyfit(ts, [p[0], q[0], r[0]], 1)
    cy = np.polyfit(ts, [p[1], q[1], r[1]], 2)
    d = (p[2] + q[2] + r[2]) / 3
    pts, miss = [], 0  # (t, x, y in frame n0, x, y in own frame, diameter)
    for dt in range(0, int(2.2 * fps)):
        n = n0 + dt
        if not cam.same_segment(n0, n):
            break
        ex, ey = np.polyval(cx, dt), np.polyval(cy, dt)
        M = cam.between(n, n0)
        best, dist = None, max(9.0, 0.45 * d)
        for b in blobs.get(n, []):
            x, y = warp(M, b[0], b[1])
            e = math.hypot(x - ex, y - ey)
            if e < dist and 0.45 < b[2] / d < 2.0:
                best, dist = (dt, x, y, b[0], b[1], b[2]), e
        if best is None:
            miss += 1
            if miss > max(4, fps / 6):
                break
            continue
        miss = 0
        pts.append(best)
        if len(pts) >= 5:
            A = np.array(pts)
            # x may bend a little through perspective once enough points support it
            cx = np.polyfit(A[:, 0], A[:, 1], 2 if len(pts) >= 12 else 1)
            cy = np.polyfit(A[:, 0], A[:, 2], 2)
            d = float(np.median(A[:, 5]))
            if not 0.35 < cy[0] / (unit * d) < 2.2:
                return None
    if len(pts) < 5:
        return None
    span = pts[-1][0] - pts[0][0] + 1
    if len(pts) < 0.5 * span:
        return None
    A = np.array(pts)
    travel = math.hypot(np.ptp(A[:, 1]), np.ptp(A[:, 2]))
    if travel < 2.5 * d:
        return None
    return Flight([n0 + int(t) for t in A[:, 0]], [(float(x), float(y)) for x, y in A[:, 3:5]], d)


# --- carrying boxes between keyframes --------------------------------------

def propagate_boxes(path: Path, keyframes: list[int], boxes: dict[int, list], check=lambda: None,
                    on_progress=lambda f: None, store=None) -> dict[int, list[list]]:
    """For each keyframe k with boxes, follow every box to the next keyframe with
    optical flow. Returns {k: [[box at k, k+1, ... next keyframe], ...]}.
    Each piece of keyframes is saved with the boxes it started from."""
    store, out = store or NoCheckpoints(), {}
    i = 0
    while i < len(keyframes) - 1:
        j = i + 1
        while j < len(keyframes) - 1 and keyframes[j] - keyframes[i] < CHUNK:
            j += 1
        keys = keyframes[i:j + 1]  # the piece ends at the keyframe where the next one starts
        name = f"flow-{keys[0]}-{keys[-1]}-{fingerprint([boxes.get(k, []) for k in keys])}"
        part = store.load(name)
        if part is None:
            part = _propagate(path, keys, boxes, check, lambda f: on_progress((i + f * (j - i)) / len(keyframes)))
            store.save(name, part)
        out.update({int(k): v for k, v in part.items()})
        i = j
    return out


def _propagate(path, keyframes, boxes, check, on_progress):
    out, prev, live = {}, None, []
    keyset = {k: i for i, k in enumerate(keyframes)}
    for n, frame in read_frames(path, keyframes[0], keyframes[-1] + 1):
        small_scale = min(1.0, 960 / max(frame.shape[:2]))
        g = cv2.cvtColor(cv2.resize(frame, None, fx=small_scale, fy=small_scale), cv2.COLOR_BGR2GRAY)
        if live and prev is not None:
            for t in live:
                t["box"], t["pts"] = _flow_box(prev, g, t["box"], t["pts"])
                t["path"].append([float(v) / small_scale for v in t["box"]])
        if n in keyset:
            check()
            on_progress(keyset[n] / len(keyframes))
            if live:
                out[live[0]["k"]] = [t["path"] for t in live]
            live = []
            for b in boxes.get(n, []):
                sb = np.array(b, float) * small_scale
                live.append({"k": n, "box": sb, "pts": _box_points(g, sb), "path": [[float(v) for v in b]]})
        prev = g
    return out


def _box_points(g, b):
    h, w = g.shape
    x1, y1, x2, y2 = b
    dx, dy = 0.2 * (x2 - x1), 0.08 * (y2 - y1)
    x1, x2, y1, y2 = int(max(0, x1 + dx)), int(min(w, x2 - dx)), int(max(0, y1 + dy)), int(min(h, y2 - dy))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    pts = cv2.goodFeaturesToTrack(g[y1:y2, x1:x2], 40, 0.01, 3)
    return None if pts is None else pts + np.array([[x1, y1]], np.float32)


def _flow_box(a, b, box, pts):
    if pts is None or len(pts) < 3:
        return box, pts
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(17, 17), maxLevel=3)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, winSize=(17, 17), maxLevel=3)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((pts - back).reshape(-1, 2), axis=1) < 1.5)
    if good.sum() < 3:
        return box, pts
    p, q = pts.reshape(-1, 2)[good], nxt.reshape(-1, 2)[good]
    shift = np.median(q - p, axis=0)
    keep = np.linalg.norm(q - p - shift, axis=1) < max(3.0, 0.1 * (box[3] - box[1]))
    return box + np.tile(shift, 2), q[keep].reshape(-1, 1, 2).astype(np.float32)
