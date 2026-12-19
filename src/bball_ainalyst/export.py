# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Writes the analysed part of a video as an MP4 with the graphics drawn in. Runs locally."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .video import VideoError, read_frames

OPTIONS = ("tags", "trail", "map", "captions", "court")
TEAM = {"A": (237, 140, 51), "B": (36, 102, 231)}  # BGR, as on the page
WHITE, DARK, YELLOW, TEAL = (255, 255, 255), (22, 16, 11), (74, 210, 255), (174, 211, 25)
MADE, MISSED, GREY = (25, 130, 7), (51, 51, 204), (126, 115, 101)
AA = cv2.LINE_AA


def label(p: dict) -> str:
    """As on the page: the id (or the name given), then the jersey number if known."""
    return (p["name"] or p["id"]) + (f" #{p['number']}" if p["number"] else "")


class Painter:
    def __init__(self, result: dict, options: set[str], highlight: set[str], court_lines):
        self.r, self.on, self.highlight, self.court_lines = result, options, highlight, court_lines
        self.fps = result["fps"]
        self.u = min(result["width"], result["height"]) / 720  # one unit is a pixel of a 720p picture
        self.font = cv2.FontFace("sans")
        self.players = [{**p, "at": {n: i for i, n in enumerate(p["frames"])}, "color": TEAM.get(p["team"], TEAM["A"])}
                        for p in result["players"]]
        self.names = {p["id"]: label(p) for p in result["players"]}
        self.ball = dict(zip(result["ball"]["frames"], result["ball"]["xy"]))
        self.map = self._map_base() if "map" in options and result["calibration"]["ok"] else None

    def px(self, v: float) -> int:
        return max(1, round(v * self.u))

    def text(self, img, text, x, y, size, color=WHITE, weight=600):
        cv2.putText(img, text, (round(x), round(y)), color, self.font, self.px(size), weight)

    def width(self, text, size, weight=600) -> int:
        (_, _, w, _) = cv2.getTextSize((1, 1), text, (0, 0), self.font, self.px(size), weight)
        return w

    @staticmethod
    def shade(img, x1, y1, x2, y2, color=DARK, alpha=0.85):
        h, w = img.shape[:2]
        x1, y1, x2, y2 = max(0, round(x1)), max(0, round(y1)), min(w, round(x2)), min(h, round(y2))
        if x2 > x1 and y2 > y1:
            part = img[y1:y2, x1:x2]
            part[:] = (part * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)

    def draw(self, img: np.ndarray, n: int) -> None:
        if "court" in self.on:
            for line in self.court_lines(n):
                cv2.polylines(img, [np.round(line).astype(np.int32)], False, TEAL, self.px(1.5), AA)
        if "tags" in self.on:
            for p in self.players:
                if n in p["at"]:
                    self._player(img, p, p["boxes"][p["at"][n]])
        if "trail" in self.on:
            self._ball(img, n)
        if self.map is not None:
            self._map(img, n)
        if "captions" in self.on:
            self._captions(img, n)

    def _player(self, img, p, box):
        x1, y1, x2, y2 = box
        cx, w, chosen = (x1 + x2) / 2, max(2, x2 - x1), p["id"] in self.highlight
        cv2.ellipse(img, (round(cx), round(y2)), (round(w / 2), max(1, round(w * 0.15))), 0, 0, 360, p["color"],
                    self.px(4 if chosen else 2.2), AA)
        name = self.names[p["id"]]
        tw, y = self.width(name, 17) + self.px(16), max(self.px(26), y1 - self.px(7))
        left = min(max(0, cx - tw / 2), img.shape[1] - tw)
        self.shade(img, left, y - self.px(23), left + tw, y)
        self.shade(img, left, y - self.px(23), left + self.px(4), y, p["color"], 1)
        self.text(img, name, left + self.px(10), y - self.px(6), 17)

    def _ball(self, img, n):
        last = None
        for f in range(n - round(0.6 * self.fps), n + 1):
            b = self.ball.get(f)
            if b and last:
                cv2.line(img, tuple(map(round, last)), tuple(map(round, b)), YELLOW, self.px(3), AA)
            last = b
        if last:
            cv2.circle(img, tuple(map(round, last)), self.px(13), WHITE, self.px(2.5), AA)

    # --- court map ---

    def _map_base(self):
        c = self.r["court"]
        xs = [q[0] for p in self.r["players"] for q in p["court"][::15] if q] + [s["court"][0] for s in self.r["shots"] if s["court"]]
        mid = c["length"] / 2
        left = sum(x < mid + 0.5 for x in xs) / len(xs) if xs else 0.5
        self.x0, x1 = (-1, mid + 1) if left > 0.97 else (mid - 1, c["length"] + 1) if left < 0.03 else (-1, c["length"] + 1)
        half = x1 - self.x0 < c["length"]
        self.m = self.r["width"] * (0.2 if half else 0.28) / (x1 - self.x0)  # pixels per metre
        base = np.full((round((c["width"] + 2) * self.m), round((x1 - self.x0) * self.m), 3), DARK, np.uint8)
        a, b = self._at((0, c["width"])), self._at((c["length"], 0))
        cv2.rectangle(base, a, b, (60, 48, 23), -1)
        for line in c["lines"]:
            cv2.polylines(base, [np.array([self._at(q) for q in line], np.int32)], False, (181, 165, 134), self.px(1.2), AA)
        for q in c["rims"].values():
            cv2.circle(base, self._at(q), max(2, round(0.25 * self.m)), TEAM["B"], self.px(1.5), AA)
        return base

    def _at(self, q) -> tuple[int, int]:
        """y is flipped: it points away from the camera."""
        return round((q[0] - self.x0) * self.m), round((self.r["court"]["width"] - q[1] + 1) * self.m)

    def _map(self, img, n):
        m = self.map.copy()
        for p in self.players:
            trail = [p["court"][p["at"][f]] for f in range(n - round(2 * self.fps), n + 1, 3) if f in p["at"]]
            trail = [self._at(q) for q in trail if q]
            if len(trail) > 1 and "trail" in self.on:
                cv2.polylines(m, [np.array(trail, np.int32)], False, p["color"], self.px(2), AA)
        for p in self.players:
            q = p["court"][p["at"][n]] if n in p["at"] else None
            if q:
                c, rad = self._at(q), self.px(10)
                cv2.circle(m, c, rad, p["color"], -1, AA)
                cv2.circle(m, c, rad, WHITE if p["id"] in self.highlight else DARK, self.px(1.6), AA)
                t = p["number"] or p["id"][1:]
                self.text(m, t, c[0] - self.width(t, 12) / 2, c[1] + self.px(4), 12)
        h, w = m.shape[:2]
        gap = self.px(14)
        H, W = img.shape[:2]
        h, w = min(h, H - gap), min(w, W - gap)
        part = img[H - h - gap:H - gap, W - w - gap:W - gap]
        part[:] = cv2.addWeighted(part, 0.12, m[:h, :w], 0.88, 0)

    # --- captions ---

    def _captions(self, img, n):
        t = n / self.fps
        judged = [s for s in self.r["shots"] if s["result"] in ("made", "missed") and (s["rim_time"] or s["time"]) <= t]
        made = [s for s in judged if s["result"] == "made"]
        if self.r["solo"]:
            score = f"Made {len(made)}/{len(judged)}"
        else:
            team = {p["id"]: p["team"] for p in self.r["players"]}
            names = {x["id"]: x["name"] or f"Team {x['id']}" for x in self.r["teams"]}
            pts = {k: sum(s["points"] or 0 for s in made if team.get(s["player"]) == k) for k in "AB"}
            score = f"{names.get('A', 'Team A')} {pts['A']} – {pts['B']} {names.get('B', 'Team B')}"
        g, x = self.px(14), self.px(14)
        w = self.width(score, 22) + self.px(24)
        self.shade(img, x, g, x + w, g + self.px(38))
        self.text(img, score, x + self.px(12), g + self.px(27), 22)
        if judged and t - (judged[-1]["rim_time"] or judged[-1]["time"]) < 2:
            s = judged[-1]
            bits = ["Made" if s["result"] == "made" else "Missed", self.names.get(s["player"], ""),
                    f"{s['distance']:.1f} m" if s["distance"] else "",
                    f"{s['arc']['entry_angle']:.0f}° entry" if s["arc"] else ""]
            line = " · ".join(b for b in bits if b)
            y = g + self.px(44)
            self.shade(img, x, y, x + self.width(line, 20) + self.px(24), y + self.px(36), MADE if s["result"] == "made" else MISSED, 0.92)
            self.text(img, line, x + self.px(12), y + self.px(25), 20)


def render(proxy: Path, result: dict, options: set[str], highlight: set[str], court_lines, dst: Path,
           on_progress=lambda f: None, check=lambda: None) -> None:
    """Draw every analysed frame and encode it together with the original sound."""
    fps = result["fps"]
    start, end = round(result["start"] * fps), round(result["end"] * fps)
    painter = Painter(result, options, highlight, court_lines)
    tmp = dst.with_suffix(".part.mp4")
    log = dst.with_suffix(".log")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{result['width']}x{result['height']}", "-r", str(fps), "-i", "-",
           "-ss", f"{start / fps:.3f}", "-t", f"{(end - start) / fps:.3f}", "-i", str(proxy),
           "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(tmp)]
    proc = None
    try:
        with log.open("wb") as err:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
            try:
                for n, frame in read_frames(proxy, start, end):
                    check()
                    painter.draw(frame, n)
                    proc.stdin.write(frame.tobytes())
                    if n % 10 == 0:
                        on_progress((n - start) / (end - start))
                proc.stdin.close()
            except BrokenPipeError:
                pass  # ffmpeg stopped: its log says why
            failed = proc.wait() != 0
        if failed:
            raise VideoError("The video could not be written. " + log.read_text("utf-8", "replace")[-300:].strip())
        tmp.replace(dst)
    finally:
        if proc and proc.poll() is None:
            proc.kill()
            proc.wait()
        tmp.unlink(missing_ok=True)
        log.unlink(missing_ok=True)
