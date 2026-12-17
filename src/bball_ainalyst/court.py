# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Court geometry and camera calibration.

Court coordinates are metres: x along the length (0 = left baseline), y from the
sideline nearest the camera (0) to the far one, z up. Left and right are as seen
from the near sideline.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

RIM_HEIGHT = 3.05


@dataclass(frozen=True)
class CourtSpec:
    key: str
    name: str
    length: float
    width: float
    rim_x: float
    key_length: float
    key_width: float
    three_radius: float
    three_side: float  # corner line distance from the sideline
    restricted: float
    circle: float = 1.8


SPECS = {
    "fiba": CourtSpec("fiba", "FIBA", 28.0, 15.0, 1.575, 5.8, 4.9, 6.75, 0.9, 1.25),
    "fiba_old": CourtSpec("fiba_old", "FIBA before 2010", 28.0, 15.0, 1.575, 5.8, 3.6, 6.25, 1.25, 1.25),
    "nba": CourtSpec("nba", "NBA", 28.65, 15.24, 1.60, 5.79, 4.88, 7.24, 0.914, 1.22, 1.83),
    "ncaa": CourtSpec("ncaa", "NCAA", 28.65, 15.24, 1.60, 5.79, 3.66, 6.75, 1.02, 1.22, 1.83),
    "highschool": CourtSpec("highschool", "US high school", 25.6, 15.24, 1.60, 5.79, 3.66, 6.02, 1.60, 1.22, 1.83),
}


def landmarks(spec: CourtSpec) -> dict[str, tuple[float, float, float]]:
    L, W, c, k = spec.length, spec.width, spec.width / 2, spec.key_width / 2
    pts = {"halfcourt_near_sideline": (L / 2, 0, 0), "halfcourt_far_sideline": (L / 2, W, 0),
           "center_spot": (L / 2, c, 0), "center_circle_near": (L / 2, c - spec.circle, 0),
           "center_circle_far": (L / 2, c + spec.circle, 0)}
    half = {"corner_near": (0, 0, 0), "corner_far": (0, W, 0),
            "key_baseline_near": (0, c - k, 0), "key_baseline_far": (0, c + k, 0),
            "freethrow_line_near": (spec.key_length, c - k, 0), "freethrow_line_far": (spec.key_length, c + k, 0),
            "freethrow_circle_top": (spec.key_length + spec.circle, c, 0),
            "three_point_top": (spec.rim_x + spec.three_radius, c, 0),
            "three_point_baseline_near": (0, spec.three_side, 0),
            "three_point_baseline_far": (0, W - spec.three_side, 0),
            "rim_center": (spec.rim_x, c, RIM_HEIGHT)}
    for name, (x, y, z) in half.items():
        pts[f"left_{name}"] = (x, y, z)
        pts[f"right_{name}"] = (L - x, y, z)
    return pts


@dataclass
class Camera:
    P: np.ndarray  # 3x4 projection
    error_px: float
    position: tuple[float, float, float]
    focal: float

    def project(self, xyz) -> np.ndarray:
        X = np.atleast_2d(np.asarray(xyz, float))
        p = np.c_[X, np.ones(len(X))] @ self.P.T
        return p[:, :2] / p[:, 2:]


def solve_camera(points: list[tuple[tuple[float, float, float], tuple[float, float]]],
                 width: int, height: int) -> Camera | None:
    """Full camera (focal length and pose) from at least 4 court points."""
    if len(points) < 4:
        return None
    obj = np.array([p[0] for p in points], np.float64)
    img = np.array([p[1] for p in points], np.float64)
    if np.linalg.matrix_rank(obj[:, :2] - obj[:, :2].mean(0), tol=0.3) < 2:
        return None

    def attempt(f: float):
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        try:
            n, rs, ts, _ = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            return None
        best = None
        for r, t in zip(rs[:n], ts[:n]):
            r, t = cv2.solvePnPRefineLM(obj, img, K, None, r, t)
            R = cv2.Rodrigues(r)[0]
            pos = (-R.T @ t).ravel()
            depth = (R @ obj.T + t)[2]
            if pos[2] <= 0.1 or pos[2] > 60 or (depth <= 0).any():
                continue  # under the floor, or looking away from the court
            proj = cv2.projectPoints(obj, r, t, K, None)[0].reshape(-1, 2)
            err = float(np.sqrt(((proj - img) ** 2).sum(1).mean()))
            if best is None or err < best[0]:
                best = (err, K @ np.c_[R, t], pos, f)
        return best

    edge = max(width, height)
    fs = list(np.geomspace(0.45 * edge, 5 * edge, 36))
    found = [a for a in map(attempt, fs) if a]
    if not found:
        return None
    best = min(found, key=lambda a: a[0])
    step = (fs[1] / fs[0]) ** 0.5
    for _ in range(12):
        near = [a for a in (attempt(best[3] * step), attempt(best[3] / step)) if a]
        best = min([best, *near], key=lambda a: a[0])
        step = step ** 0.6
    return Camera(best[1], best[0], tuple(float(v) for v in best[2]), float(best[3]))


def ground_homography(P: np.ndarray) -> np.ndarray:
    """Image pixel -> court (x, y) on the floor."""
    return np.linalg.inv(P[:, [0, 1, 3]])


def to_court(H: np.ndarray, u: float, v: float) -> tuple[float, float] | None:
    q = H @ np.array([u, v, 1.0])
    # Points above the horizon project with the opposite sign.
    foot = np.linalg.inv(H) @ np.array([q[0] / q[2], q[1] / q[2], 1.0])
    if abs(q[2]) < 1e-12 or foot[2] <= 0:
        return None
    return float(q[0] / q[2]), float(q[1] / q[2])


def rim_position(spec: CourtSpec, side: str) -> tuple[float, float]:
    return (spec.rim_x if side == "left" else spec.length - spec.rim_x, spec.width / 2)


def is_three(spec: CourtSpec, x: float, y: float, side: str) -> bool:
    if side == "right":
        x = spec.length - x
    inside_band = spec.three_side <= y <= spec.width - spec.three_side
    return not inside_band or np.hypot(x - spec.rim_x, y - spec.width / 2) > spec.three_radius


def zone(spec: CourtSpec, x: float, y: float, side: str) -> str:
    if side == "right":
        x = spec.length - x
    if x > spec.length / 2:
        return "backcourt"
    if is_three(spec, x, y, "left"):
        corner = x < spec.rim_x + np.sqrt(max(0, spec.three_radius ** 2 - (spec.width / 2 - spec.three_side) ** 2))
        return "corner three" if corner else "above-the-break three"
    if np.hypot(x - spec.rim_x, y - spec.width / 2) < 2.0:
        return "at the rim"
    if x <= spec.key_length and abs(y - spec.width / 2) <= spec.key_width / 2:
        return "paint"
    return "mid-range"
