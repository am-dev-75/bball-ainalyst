# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Runs an analysis: local motion maths, then the inference stages, then statistics."""
from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from . import analysis, motion, shots, stages, tracking, video
from .motion import CameraTrack, Flight
from .checkpoints import NoCheckpoints
from .providers import CutOff, Image, InferenceRequest, Interrupted, ProviderError
from .providers.session import BudgetExceeded, Cancelled, InferenceSession, Unreachable

EVENT_WINDOW = 8.0  # seconds
EVENT_EDGE = 896


def keyframe_numbers(start: int, end: int, fps: float, sample_fps: float) -> list[int]:
    step = max(1, round(fps / sample_fps))
    return list(range(start, end, step))


def estimate(provider, info: video.VideoInfo, start: int, end: int, settings: dict, price) -> dict:
    """Rough cost before anything is sent. Output length is the uncertain part."""
    n = len(keyframe_numbers(start, end, info.fps, settings["sample_fps"]))
    seconds = (end - start) / info.fps
    full = provider.image_tokens(*provider.fit_size(info.width, info.height, settings["image_edge"]))
    small = provider.image_tokens(*provider.fit_size(info.width, info.height, EVENT_EDGE))
    per = settings["frames_per_request"]
    tracks, windows, shots_n = math.ceil(n / per), math.ceil(seconds / EVENT_WINDOW), seconds / 9
    tokens_in = 6 * full + n * full + tracks * 900 + n * small + windows * 1300 + shots_n * (12 * 500 + 600)

    def out(players):  # boxes, then thinking and the smaller stages
        return n * (40 + 55 * players) * 1.6 + 1500 + windows * 900 + shots_n * 350

    low, high = out(1), out(10)
    money = [None if price is None else round((tokens_in * price[0] + o * price[1]) / 1e6, 2) for o in (low, high)]
    return {"frames": n, "requests": round(1 + tracks + windows + shots_n), "input_tokens": round(tokens_in),
            "output_tokens": [round(low), round(high)], "cost_usd": money}


class Pipeline:
    def __init__(self, proxy: Path, session: InferenceSession, settings: dict, start: int, end: int,
                 edits: dict, progress=lambda stage, f: None, store=None):
        self.proxy, self.session, self.settings = proxy, session, settings
        self.store = store or NoCheckpoints()
        self.gaps: list[dict] = []
        self.start, self.end, self.edits, self.progress = start, end, edits, progress
        self.info = video.probe(proxy)
        self.provider = session.provider
        self.coords = self.provider.config.coords

    def check(self):
        if self.session.cancel.is_set():
            raise Cancelled

    MAX_FAILURES_IN_A_ROW = 5

    def _parallel(self, stage: str, jobs: list, work, describe) -> list:
        """Run work(job) concurrently and keep order. A job the model keeps failing does
        not stop the others: it is tried once more at the end, then left as a gap with
        None for its result. Many failures in a row mean the service itself is down, and
        stop the run; so do Stop and the spending limit."""
        results, failed = [None] * len(jobs), {}
        for attempt in (1, 2):
            todo = [i for i in range(len(jobs)) if attempt == 1 or i in failed]
            if not todo:
                break
            label = stage if attempt == 1 else f"{stage}: trying {len(todo)} failed part{'s' if len(todo) > 1 else ''} again"
            self.progress(label, 0)
            done, in_a_row = 0, 0
            with ThreadPoolExecutor(max(1, self.provider.config.concurrency)) as pool:
                futures = {pool.submit(work, jobs[i]): i for i in todo}
                try:
                    for f in as_completed(futures):
                        i = futures[f]
                        try:
                            results[i] = f.result()
                            failed.pop(i, None)
                            in_a_row = 0
                        except (BudgetExceeded, Unreachable):
                            raise
                        except ProviderError as e:
                            failed[i], in_a_row = e, in_a_row + 1
                            self.session.log(f"{stage}: failed: {str(e)[:300]}")
                            if in_a_row >= self.MAX_FAILURES_IN_A_ROW:
                                raise ProviderError(f"Stopped after {in_a_row} requests in a row failed ({stage}). "
                                                    f"The last error: {e}") from e
                        done += 1
                        self.progress(label, done / len(todo))
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
        for i, e in sorted(failed.items()):
            self.gaps.append({**describe(jobs[i]), "error": str(e)[:300]})
            self.session.log(f"Left out: {self.gaps[-1]}")
        return results

    def run(self) -> analysis.Raw:
        info, fps = self.info, self.info.fps
        say = lambda stage: (lambda f: self.progress(stage, f))
        cam = motion.track_camera(self.proxy, self.start, self.end, say("Reading camera movement"), self.check,
                                  self.store)
        blobs = motion.find_ball_blobs(self.proxy, cam, self.end, fps, say("Following the ball"), self.check,
                                       self.store)
        flights = motion.find_flights(blobs, cam, fps)
        setup = self._setup(cam, flights)
        keys = keyframe_numbers(self.start, self.end, fps, self.settings["sample_fps"])
        if setup["scene"] == "not_basketball":
            keys = []
        dets, balls = self._detect(keys, setup)
        keys = [k for k in keys if k in dets]  # frames the model could not do are left out, not shown as empty
        for fix in tracking.repair_runs(keys, dets, cam, fps, info.height):
            self.session.log(f"Boxes of {fix['from']}-{fix['to']} s were out of place; moved back with {fix['map']}")
        flow = motion.propagate_boxes(self.proxy, keys, {k: [d["box"] for d in v] for k, v in dets.items()},
                                      self.check, say("Joining player tracks"), self.store)
        raw = analysis.Raw(info.width, info.height, fps, self.start, self.end, cam, setup, keys, dets, balls,
                           flow, flights, {}, [], self.gaps)
        scene = analysis.Scene(raw, self.edits)
        raw.verdicts = self._judge_shots(scene)
        raw.events = self._events(scene) if keys else []
        return raw

    # --- stages ---

    def _size(self, edge: int) -> tuple[int, int]:
        return self.provider.fit_size(self.info.width, self.info.height, edge)

    def _scale(self, size) -> tuple[float, float]:
        if self.coords == "norm1000":
            return self.info.width / 1000, self.info.height / 1000
        return self.info.width / size[0], self.info.height / size[1]

    def _setup(self, cam: CameraTrack, flights: list[Flight]) -> dict:
        self.progress("Understanding the scene", 0)
        # One frame from the middle of each of the longest camera shots, then evenly spread ones.
        seg_ids, counts = np.unique(cam.segment, return_counts=True)
        picks = []
        for s in seg_ids[np.argsort(-counts)][:4]:
            idx = np.where(cam.segment == s)[0]
            picks.append(self.start + int(idx[len(idx) // 2]))
        n = self.end - self.start
        for i in np.linspace(0.04, 0.96, 6):
            if len(picks) < 8:
                picks.append(self.start + int(i * (n - 1)))
        picks = sorted(set(picks))
        size = self._size(max(self.settings["image_edge"], 1280))
        frames = video.grab(self.proxy, picks)
        picks = [p for p in picks if p in frames]
        out = self.session.infer(InferenceRequest(
            "setup", stages.SYSTEM, stages.setup_prompt(len(picks), stages.coords_note(self.coords, *size)),
            stages.SETUP_SCHEMA,
            [Image(video.jpeg(frames[p], size, 90), f"Image {i} (t={p / self.info.fps:.2f}s)")
             for i, p in enumerate(picks, 1)], effort="medium"))
        sx, sy = self._scale(size)
        rims, points = [], []
        for r in out["rims"]:
            if 1 <= r["image"] <= len(picks) and len(r["box"]) == 4:
                x1, y1, x2, y2 = r["box"]
                if x2 > x1:
                    rims.append({"frame": picks[r["image"] - 1], "side": r["side"], "x": round((x1 + x2) / 2 * sx, 1),
                                 "y": round((y1 + y2) / 2 * sy, 1), "w": round((x2 - x1) * sx, 1)})
        for p in out["landmarks"]:
            if 1 <= p["image"] <= len(picks) and not p["name"].endswith("rim_center"):
                points.append({"frame": picks[p["image"] - 1], "name": p["name"],
                               "x": round(p["x"] * sx, 1), "y": round(p["y"] * sy, 1)})
        if cam.static:  # several readings of the same fixed rim: take the median
            for side in ("left", "right"):
                same = [r for r in rims if r["side"] == side]
                if len(same) > 1:
                    rims = [r for r in rims if r["side"] != side] + [{**same[0], **{
                        k: round(float(np.median([r[k] for r in same])), 1) for k in "xyw"}}]
        rims, rim_check = self._check_rim(cam, flights, rims)
        ids = set()
        players = []
        for p in out["players"]:
            if p["id"] and p["id"] not in ids:
                ids.add(p["id"])
                players.append(p)
        return {"scene": out["scene"], "court_type": out["court_type"], "summary": out["summary"],
                "teams": out["teams"], "players": players, "rim_points": rims, "court_points": points, "rim_check": rim_check}

    def _check_rim(self, cam: CameraTrack, flights: list[Flight], rims: list[dict]) -> tuple[list[dict], dict]:
        """Compare the rim the model placed with the one the ball's arcs point at. When
        they disagree, a close-up of each spot settles it; else the user is asked."""
        sizes = [r["w"] for r in rims] or [2.2 * float(np.median([f.diameter for f in flights]))] if flights else []
        hint = shots.rim_from_flights(flights, cam, self.info.fps, float(np.median(sizes)) if sizes else 0, self.info.width)
        doubt = shots.rim_doubt(hint, rims, flights, cam, self.info.fps)
        check = {"hint": hint, "corrected": False, "closeup": None}
        if not doubt:
            return rims, check
        self.progress("Checking the rim", 0)
        first = next((r for r in rims if r["side"] == doubt["side"]), None)
        n = first["frame"] if first else self.start + (self.end - self.start) // 2
        frame = video.grab(self.proxy, [n]).get(n)
        if frame is None:
            return rims, check
        spots = [doubt] + ([first] if first else [])
        crops = [self._closeup(frame, s["x"], s["y"], max(2.5 * s["w"], 96)) for s in spots]
        size = crops[0][1]
        try:  # a check that cannot be done leaves the warning to the user
            out = self.session.infer(InferenceRequest(
                "rim", stages.SYSTEM, stages.rim_prompt(len(crops), stages.coords_note(self.coords, *size)),
                stages.RIM_SCHEMA,
                [Image(img, f"Close-up {i}: x {o[0]}-{o[0] + round(z[0] * o[2])}, y {o[1]}-{o[1] + round(z[1] * o[2])} of the frame "
                            f"(t={n / self.info.fps:.2f}s)") for i, (img, z, o) in enumerate(crops, 1)]))
        except (BudgetExceeded, Unreachable):
            raise
        except ProviderError as e:
            self.gaps.append({"stage": "rim", "from": round(n / self.info.fps, 1), "to": round(n / self.info.fps, 1),
                              "error": str(e)[:300]})
            return rims, check
        found = {}
        for c in out["closeups"]:
            if 1 <= c["image"] <= len(crops) and c["ring_visible"] and len(c["box"]) == 4 and c["box"][2] > c["box"][0]:
                _, (cw, ch), (ox, oy, s) = crops[c["image"] - 1]
                kx, ky = (cw / 1000, ch / 1000) if self.coords == "norm1000" else (1, 1)
                x1, y1, x2, y2 = c["box"]
                found[c["image"]] = (ox + (x1 + x2) / 2 * kx * s, oy + (y1 + y2) / 2 * ky * s, (x2 - x1) * kx * s)
        ring = found.get(1)
        # The arcs give the spot only to a cell or so; the close-up places the ring itself.
        confirmed = ring is not None and math.hypot(ring[0] - doubt["x"], ring[1] - doubt["y"]) < doubt["w"] + 12
        check["closeup"] = "confirmed" if confirmed else "not_confirmed"
        if confirmed:
            w = ring[2] if 0.5 * doubt["w"] < ring[2] < 2 * doubt["w"] else doubt["w"]
            check["corrected"] = True
            rims = [r for r in rims if r["side"] != doubt["side"]] + [
                {"frame": n, "side": doubt["side"], "x": round(ring[0], 1), "y": round(ring[1], 1), "w": round(w, 1)}]
        return rims, check

    def _closeup(self, frame, cx, cy, half):
        """A crop around (cx, cy), its size as sent, and (left, top, frame pixels per sent pixel)."""
        h, w = frame.shape[:2]
        x1, x2 = int(max(0, cx - half)), int(min(w, cx + half))
        y1, y2 = int(max(0, cy - half)), int(min(h, cy + half))
        part = frame[y1:max(y2, y1 + 8), x1:max(x2, x1 + 8)]
        s = 512 / max(part.shape[:2])
        img = cv2.resize(part, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        return video.jpeg(img), (img.shape[1], img.shape[0]), (x1, y1, 1 / s)

    def _detect(self, keys: list[int], setup: dict):
        size = self._size(self.settings["image_edge"])
        per, fps = self.settings["frames_per_request"], self.info.fps
        groups = [keys[i:i + per] for i in range(0, len(keys), per)]
        roster, note = stages.roster_text(setup), stages.coords_note(self.coords, *size)
        sx, sy = self._scale(size)

        def work(group):
            frames = video.grab(self.proxy, group)
            group = [k for k in group if k in frames]
            if not group:
                return {}, {}
            try:
                out = self.session.infer(InferenceRequest(
                    "track", stages.SYSTEM, stages.track_prompt(len(group), roster, note), stages.TRACK_SCHEMA,
                    [Image(video.jpeg(frames[k], size), f"Image {i} (t={k / fps:.2f}s)") for i, k in enumerate(group, 1)],
                    splittable=len(group) > 1))
            except (CutOff, Interrupted):
                if len(group) == 1:
                    raise
                # Too much to write for this many frames, or a model that keeps failing on them:
                # ask for each half on its own.
                half = len(group) // 2
                dets, balls = {}, {}
                for part in (group[:half], group[half:]):
                    d, b = work(part)
                    dets.update(d)
                    balls.update(b)
                return dets, balls
            dets, balls = {}, {}
            for f in out["frames"]:
                if not 1 <= f["image"] <= len(group):
                    continue
                k, found = group[f["image"] - 1], []
                for p in f["players"]:
                    if len(p["box"]) != 4:
                        continue
                    x1, y1, x2, y2 = p["box"]
                    box = [max(0.0, min(x1, x2) * sx), max(0.0, min(y1, y2) * sy),
                           min(self.info.width, max(x1, x2) * sx), min(self.info.height, max(y1, y2) * sy)]
                    if box[2] - box[0] >= 4 and box[3] - box[1] >= 10:
                        found.append({"id": p["id"], "team": p["team"], "number": p["number"].strip().lstrip("#"),
                                      "box": [round(v, 1) for v in box], "has_ball": p["has_ball"],
                                      "action": p["action"]})
                dets[k] = found
                if f["ball"]["visible"]:
                    balls[k] = {"x": round(f["ball"]["x"] * sx, 1), "y": round(f["ball"]["y"] * sy, 1)}
            for k in group:  # an image the answer skipped: nobody seen there
                dets.setdefault(k, [])
            return dets, balls

        span = lambda g: {"stage": "players", "from": round(g[0] / fps, 1), "to": round(g[-1] / fps, 1)}
        dets, balls = {}, {}
        for part in self._parallel("Finding players and ball", groups, work, span):
            if part:
                dets.update(part[0])
                balls.update(part[1])
        return dets, balls

    def _judge_shots(self, scene: analysis.Scene) -> dict[str, dict]:
        raw, fps = scene.raw, self.info.fps

        def work(a):
            rel = a["release"] if a["release"] is not None else None
            lo, hi = raw.start, raw.end - 1
            clamp = lambda n: int(min(hi, max(lo, n)))
            shooter = [clamp(rel + s * fps) for s in (-0.5, -0.2, 0.0, 0.25)] if rel is not None else []
            near = [clamp(a["frame"] + s * fps) for s in (-0.3, -0.15, 0.0, 0.12, 0.24, 0.36, 0.5, 0.7)]
            frames = video.grab(self.proxy, shooter + near)
            images = []
            for n in dict.fromkeys(shooter):
                box = scene.boxes.get(a["player"], {}).get(n)
                if box and n in frames:
                    h = box[3] - box[1]
                    images.append(Image(self._crop(frames[n], (box[0] + box[2]) / 2, box[1] + 0.35 * h, 1.1 * h),
                                        f"Shooter, t={n / fps:.2f}s"))
            count = len(images)
            for n in dict.fromkeys(near):
                rim = next((r for r in shots.rim_at(scene.cal.rims, raw.cam, n) if r["side"] == a["side"]), None)
                if rim and n in frames:
                    images.append(Image(self._crop(frames[n], rim["x"], rim["y"] + 0.4 * rim["w"], 1.9 * rim["w"]),
                                        f"Rim, t={n / fps:.2f}s"))
            return a["key"], self.session.infer(InferenceRequest(
                "shot", stages.SYSTEM, stages.shot_prompt(count, len(images) - count), stages.SHOT_SCHEMA, images))

        span = lambda a: {"stage": "shot", "key": a["key"], "from": round(a["frame"] / fps, 1), "to": round(a["frame"] / fps, 1)}
        return dict(r for r in self._parallel("Judging shots", scene.attempts, work, span) if r)

    def _crop(self, frame, cx, cy, half) -> bytes:
        h, w = frame.shape[:2]
        half = max(half, 48)
        x1, x2 = int(max(0, cx - half)), int(min(w, cx + half))
        y1, y2 = int(max(0, cy - half)), int(min(h, cy + half))
        part = frame[y1:max(y2, y1 + 8), x1:max(x2, x1 + 8)]
        s = 512 / max(part.shape[:2])
        return video.jpeg(cv2.resize(part, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA))

    def _events(self, scene: analysis.Scene) -> list[dict]:
        raw, fps = scene.raw, self.info.fps
        size = self._size(EVENT_EDGE)
        per = max(2, round(EVENT_WINDOW * self.settings["sample_fps"]))
        windows = [raw.keyframes[i:i + per] for i in range(0, len(raw.keyframes), per)]
        roster = stages.roster_text({**raw.setup, "players": scene.players})
        solo = raw.setup["scene"] == "solo_shooting" or len(scene.players) <= 1

        def work(group):
            if not any(raw.dets.get(k) for k in group):
                return []
            frames = video.grab(self.proxy, group)
            t0, t1 = group[0] / fps, group[-1] / fps
            listed = []
            for a in scene.attempts:
                v = raw.verdicts.get(a["key"], {})
                at = (a["release"] if a["release"] is not None else a["frame"]) / fps
                if t0 - 1 <= at <= t1 + 1 and v.get("is_shot", True):
                    listed.append(f"- {at:.1f}s by {a['player'] or 'unknown'}: {v.get('result', a['local_result'])}")
            images = [Image(video.jpeg(self._tagged(frames[k], k, scene), size, 80), f"t={k / fps:.2f}s")
                      for k in group if k in frames]
            out = self.session.infer(InferenceRequest(
                "events", stages.SYSTEM,
                stages.events_prompt(t0, t1, roster, "\n".join(listed) or "- none", solo),
                stages.EVENTS_SCHEMA, images, effort="medium"))
            return [e for e in out["events"] if t0 - 0.6 <= e["time"] <= t1 + 0.6]

        span = lambda g: {"stage": "events", "from": round(g[0] / fps, 1), "to": round(g[-1] / fps, 1)}
        return sorted((e for part in self._parallel("Reading the play", windows, work, span) if part for e in part),
                      key=lambda e: e["time"])

    def _tagged(self, frame, n, scene):
        frame = frame.copy()
        s = self.info.width / 1280
        for p in scene.players:
            if box := scene.boxes[p["id"]].get(n):
                x, y = int((box[0] + box[2]) / 2), int(max(22 * s, box[1] - 6 * s))
                (tw, th), _ = cv2.getTextSize(p["id"], cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, 2)
                cv2.rectangle(frame, (x - tw // 2 - 4, y - th - 5), (x + tw // 2 + 4, y + 4), (30, 30, 30), -1)
                cv2.putText(frame, p["id"], (x - tw // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 255, 255), 2,
                            cv2.LINE_AA)
        return frame


def player_report(session: InferenceSession, result: dict, pid: str) -> dict:
    p = next(q for q in result["players"] if q["id"] == pid)
    data = {"player": {k: p[k] for k in ("id", "name", "number", "team", "description")},
            "session": {"type": result["scene"], "summary": result["summary"],
                        "seconds_analysed": round(result["end"] - result["start"], 1),
                        "court_calibrated": result["calibration"]["ok"],
                        "calibration_quality": result["calibration"]["quality"]},
            "stats": p["stats"], "grade": p["grade"],
            "shots": [{k: v for k, v in s.items() if k not in ("key", "court", "side", "edited")}
                      for s in result["shots"] if s["player"] == pid],
            "events": [e for e in result["events"] if pid in (e["player"], e["other_player"])]}
    return session.infer(InferenceRequest("report", stages.SYSTEM, stages.report_prompt(json.dumps(data, indent=1)),
                                          stages.REPORT_SCHEMA, effort="low"))  # writing from numbers needs little thought


# --- storage ---

def save_raw(raw: analysis.Raw, folder: Path) -> None:
    np.savez_compressed(folder / "camera.npz", to_ref=raw.cam.to_ref, segment=raw.cam.segment,
                        start=raw.cam.start, static=raw.cam.static)
    body = {k: getattr(raw, k) for k in ("width", "height", "fps", "start", "end", "setup", "keyframes", "dets",
                                         "balls", "verdicts", "events", "gaps")}
    body["flow"] = {k: [[[round(v, 1) for v in b] for b in path] for path in paths] for k, paths in raw.flow.items()}
    body["flights"] = [f.to_dict() for f in raw.flights]
    tmp = folder / "raw.json.tmp"
    tmp.write_text(json.dumps(body), "utf-8")
    tmp.replace(folder / "raw.json")


def load_raw(folder: Path) -> analysis.Raw | None:
    if not (folder / "raw.json").exists():
        return None
    b = json.loads((folder / "raw.json").read_text("utf-8"))
    c = np.load(folder / "camera.npz")
    cam = CameraTrack(int(c["start"]), c["to_ref"], c["segment"], bool(c["static"]))
    ints = lambda d: {int(k): v for k, v in d.items()}
    return analysis.Raw(b["width"], b["height"], b["fps"], b["start"], b["end"], cam, b["setup"], b["keyframes"],
                        ints(b["dets"]), ints(b["balls"]), ints(b["flow"]),
                        [Flight.from_dict(f) for f in b["flights"]], b["verdicts"], b["events"], b.get("gaps", []))
