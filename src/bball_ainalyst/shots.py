# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Finds shot attempts from the ball's arcs and measures them."""
from __future__ import annotations

import math

import numpy as np

from .court import RIM_HEIGHT, CourtSpec, rim_position
from .motion import CameraTrack, Flight, warp

G = 9.81


def rim_at(rims: list[dict], cam: CameraTrack, n: int) -> list[dict]:
    """Rims in the pixels of frame n: {side, x, y, w}."""
    best = {}
    for r in rims:
        if not cam.same_segment(r["frame"], n):
            continue
        gap = abs(r["frame"] - n)
        if r["side"] not in best or gap < best[r["side"]][0]:
            M = cam.between(r["frame"], n)
            x, y = warp(M, r["x"], r["y"])
            x2, y2 = warp(M, r["x"] + r["w"], r["y"])
            best[r["side"]] = (gap, {"side": r["side"], "x": x, "y": y, "w": math.hypot(x2 - x, y2 - y)})
    return [v for _, v in best.values()]


def find_attempts(flights: list[Flight], rims: list[dict], cam: CameraTrack, fps: float) -> list[dict]:
    """Moments when the ball reached a rim: {frame, side, rim, result, made_hint}."""
    hits = []
    for f in flights:
        vy = np.gradient([p[1] for p in f.xy], f.frames) if len(f.frames) > 2 else [0] * len(f.frames)
        for i, (n, (x, y)) in enumerate(zip(f.frames, f.xy)):
            for r in rim_at(rims, cam, n):
                dx, dy = (x - r["x"]) / r["w"], (y - r["y"]) / r["w"]
                arriving = vy[i] > 0 and abs(dx) < 1.1 and -1.1 < dy < 0.7 and \
                    min(p[1] for p in f.xy[:i + 1]) < r["y"] - 0.9 * r["w"]
                leaving = i == 0 and abs(dx) < 1.2 and -1.0 < dy < 1.3
                if arriving or leaving:
                    hits.append((n, r["side"], f, i, dx, dy, r["w"]))
    hits.sort(key=lambda h: h[0])
    groups: list[list] = []
    for h in hits:
        if groups and h[1] == groups[-1][-1][1] and h[0] - groups[-1][-1][0] < 1.3 * fps:
            groups[-1].append(h)
        else:
            groups.append([h])
    out = []
    for g in groups:
        result = "unclear"
        for n, side, f, i, dx, dy, w in g:
            if i != 0:
                continue
            top = min(p[1] for p in f.xy)
            steps = max(1, f.frames[-1] - f.frames[0])
            vx = abs(f.xy[-1][0] - f.xy[0][0]) / steps / w * fps
            rises = f.xy[0][1] - top > 0.25 * w
            drops = f.xy[-1][1] - f.xy[0][1] > 0.8 * w
            if not rises and drops and abs(dx) < 0.75 and -0.1 < dy < 1.3 and vx < 4.0:
                result = "made"
            elif rises or abs(dx) >= 0.75:
                result = "missed"
        out.append({"frame": g[0][0], "side": g[0][1], "local_result": result})
    return out


def assign_shooter(attempt: dict, keyframes, dets, owner, boxes, flights, cam, fps) -> None:
    """Who released it and when. owner maps (keyframe, detection) -> player id."""
    t_rim = attempt["frame"]
    attempt.update(player="", release=None)
    for k in reversed([k for k in keyframes if t_rim - 3.0 * fps <= k <= t_rim - 0.2 * fps]):
        if not cam.same_segment(k, t_rim):
            break
        holder = next((i for i, d in enumerate(dets.get(k, [])) if d["has_ball"] and (k, i) in owner), None)
        if holder is None:
            continue
        attempt["player"] = owner[(k, holder)]
        nxt = next((q for q in keyframes if q > k), t_rim)
        # The ball was still held at k and gone at the next keyframe: look for the
        # first frame of the arc in between, else take the middle.
        rise = [f.frames[0] for f in flights if k <= f.frames[0] <= min(nxt + 0.2 * fps, t_rim)]
        attempt["release"] = int(min(rise) if rise else min(k + (nxt - k) / 2, t_rim - 0.4 * fps))
        attempt["release"] = max(attempt["release"], k)
        return


def measure_arc(attempt: dict, flights: list[Flight], cam: CameraTrack, camera_at, spec: CourtSpec,
                feet: tuple[float, float] | None, fps: float) -> dict | None:
    """Release angle, entry angle, release height and peak from the flight seen in
    the image. The ball is assumed to travel in the vertical plane from the
    shooter's feet to the rim. Returns None unless the result obeys gravity."""
    if feet is None or attempt["release"] is None:
        return None
    rim = np.array(rim_position(spec, attempt["side"]))
    start = np.array(feet)
    span = float(np.linalg.norm(rim - start))
    if span < 1.0:
        return None
    u = (rim - start) / span
    obs = []
    for f in flights:
        for n, (x, y) in zip(f.frames, f.xy):
            if attempt["release"] - 2 <= n <= attempt["frame"]:
                P = camera_at(n)
                if P is None:
                    continue
                # Ball at start + s*u, height z: two image equations, two unknowns.
                A = np.zeros((2, 2))
                b = np.zeros(2)
                base = P @ np.array([*start, 0, 1.0])
                ds, dz = P @ np.array([*u, 0, 0]), P[:, 2]
                for r, v in enumerate((x, y)):
                    A[r] = ds[r] - v * ds[2], dz[r] - v * dz[2]
                    b[r] = v * base[2] - base[r]
                if abs(np.linalg.det(A)) < 1e-9 * np.abs(A).max() ** 2 or np.linalg.cond(A) > 60:
                    continue
                s, z = np.linalg.solve(A, b)
                obs.append(((n - attempt["release"]) / fps, s, z))
    if len(obs) < 8:
        return None
    o = np.array(obs)
    if np.ptp(o[:, 0]) < 0.3:
        return None
    keep = np.ones(len(o), bool)
    for _ in range(3):
        cs = np.polyfit(o[keep, 0], o[keep, 1], 1)
        cz = np.polyfit(o[keep, 0], o[keep, 2], 2)
        res = np.hypot(np.polyval(cs, o[:, 0]) - o[:, 1], np.polyval(cz, o[:, 0]) - o[:, 2])
        keep = res < max(0.15, 2.5 * np.median(res))
    g_seen, vs = -2 * cz[0], cs[0]
    if not 6.5 < g_seen < 13.5 or vs < 1.0 or float(np.median(res)) > 0.25:
        return None
    # Refit with true gravity, which steadies the ends of the curve.
    t, z = o[keep, 0], o[keep, 2] + 0.5 * G * o[keep, 0] ** 2
    vz, z0 = np.polyfit(t, z, 1)
    # The ball comes into view a little after it leaves the hands. Walk the curve
    # back to just in front of the shooter, at most 0.35 s before the first sighting.
    first = float(o[keep, 0].min())
    back = float(np.clip((0.15 - cs[1]) / vs, first - 0.35, first))
    z0, vz = z0 + vz * back - 0.5 * G * back ** 2, vz - G * back
    peak = z0 + vz * vz / (2 * G)
    if not 0.8 < z0 < 3.6 or not RIM_HEIGHT < peak < 9 or vz <= 0:
        return None
    entry = math.atan2(math.sqrt(2 * G * (peak - RIM_HEIGHT)), vs)
    return {"release_angle": round(math.degrees(math.atan2(vz, vs)), 1),
            "entry_angle": round(math.degrees(entry), 1),
            "release_height": round(float(z0), 2), "peak_height": round(float(peak), 2),
            "release_speed": round(math.hypot(vz, vs), 1), "measured_gravity": round(float(g_seen), 1),
            "points": int(keep.sum())}


def decided(attempts: list[dict]) -> int:
    return sum(a["local_result"] != "unclear" for a in attempts)


def rim_from_flights(flights: list[Flight], cam: CameraTrack, fps: float, w: float, width: int) -> dict | None:
    """The spot that explains the most attempts if the rim were there. A made shot
    drops straight through the ring and a miss bounces off it, so the ball's own
    arcs point at the rim. Fixed camera only: a moving one has no single spot."""
    if not cam.static or not flights or w <= 0:
        return None
    cell = w / 3
    scored = []
    for cx, cy in {(round(x / cell), round(y / cell)) for f in flights for x, y in f.xy}:
        x, y = cx * cell, cy * cell
        side = "left" if x < width / 2 else "right"
        a = find_attempts(flights, [{"frame": cam.start, "side": side, "x": x, "y": y, "w": w}], cam, fps)
        scored.append(((decided(a), sum(q["local_result"] == "made" for q in a)), x, y, side))
    best = max(scored)
    if best[0][0] < 2:
        return None
    # Neighbouring cells tie: take the middle of the ones next to the best.
    near = [s for s in scored if s[0] == best[0] and math.hypot(s[1] - best[1], s[2] - best[2]) < 1.5 * w]
    return {"frame": cam.start, "side": best[3], "x": round(float(np.mean([s[1] for s in near])), 1),
            "y": round(float(np.mean([s[2] for s in near])), 1), "w": round(w, 1),
            "decided": best[0][0], "made": best[0][1]}


def rim_doubt(hint: dict | None, rims: list[dict], flights: list[Flight], cam: CameraTrack, fps: float) -> dict | None:
    """The suggested rim when the ball's arcs disagree with the rim in use, else None."""
    if not hint:
        return None
    same = rim_at([r for r in rims if r["side"] == hint["side"]], cam, hint["frame"])
    current = None
    if same:
        r = same[0]
        if math.hypot(r["x"] - hint["x"], r["y"] - hint["y"]) < 0.6 * max(r["w"], hint["w"]):
            return None
        current = decided(find_attempts(flights, [r | {"frame": hint["frame"]}], cam, fps))
        if hint["decided"] < max(3, 2 * current + 1):
            return None
    return {**hint, "current": current}
