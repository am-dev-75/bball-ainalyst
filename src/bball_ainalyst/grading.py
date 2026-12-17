# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Transparent grades. Each part is a 0-100 score from measured numbers, pulled
towards 70 when there is little evidence. Parts without evidence are left out."""
from __future__ import annotations

LETTERS = [(93, "A"), (90, "A-"), (87, "B+"), (83, "B"), (80, "B-"), (77, "C+"), (73, "C"), (70, "C-"),
           (67, "D+"), (60, "D")]


def letter(score: float) -> str:
    return next((name for floor, name in LETTERS if score >= floor), "F")


def _n(count, one, many=None):
    return f"{count} {one if count == 1 else many or one + 's'}"


def _part(name, weight, raw, evidence, needed, why):
    """evidence/needed sets how far the score may move away from the neutral 70."""
    trust = evidence / (evidence + needed)
    score = 70 + (max(0, min(100, raw)) - 70) * trust
    return {"name": name, "weight": weight, "score": round(score), "letter": letter(score),
            "confidence": round(trust, 2), "why": why}


def grade(s: dict, solo: bool) -> dict:
    parts = []
    att = s["fg"]["attempts"]
    if att:
        expected = s["expected_per_shot"] or 0.95
        parts.append(_part("Shooting", 35, 70 + 45 * (s["points_per_shot"] - expected), att, 4,
                           f"{s['points_per_shot']:.2f} points per shot against {expected:.2f} typical from those spots "
                           f"({s['fg']['made']}/{att})."))
    if s["arcs_measured"]:
        a, spread, n = s["entry_angle"], s["release_angle_spread"], s["arcs_measured"]
        off = max(0.0, 43 - a, a - 50)
        raw = 95 - 3.5 * off - (max(0.0, spread - 2) * 4 if spread is not None else 0)
        why = f"Ball enters the rim at {a:.0f}° on average (43-50° is ideal)"
        why += f", release angle varies by ±{spread:.1f}°." if spread is not None else "."
        parts.append(_part("Shot arc", 15, raw, n, 3, why))
    if s["form_checked"]:
        issues, n = sum(s["form_issues"].values()), s["form_checked"]
        parts.append(_part("Shooting form", 15, 92 - 30 * issues / n, n, 3,
                           f"{_n(issues, 'form issue')} seen in {_n(n, 'shot')}."))
    if not solo:
        if att and s["expected_per_shot"]:
            contested = s["contested"]["attempts"] / att
            raw = 70 + 90 * (s["expected_per_shot"] - 0.95) - 15 * (contested - 0.4)
            parts.append(_part("Shot selection", 15, raw, att, 4,
                               f"Average shot worth {s['expected_per_shot']:.2f} points, {contested:.0%} contested."))
        handled = s["passes"] + s["assists"] + s["turnovers"] + s["screens"]
        if handled:
            raw = 70 + 8 * s["assists"] + 2 * s["passes"] + 2 * s["screens"] - 14 * s["turnovers"]
            parts.append(_part("Playmaking", 20, raw, handled, 4,
                               f"{_n(s['passes'], 'pass', 'passes')}, {_n(s['assists'], 'assist')}, {_n(s['turnovers'], 'turnover')}."))
        hustle = s["rebounds"] + s["steals"] + s["blocks"] + s["fouls"]
        if hustle:
            raw = 72 + 7 * s["rebounds"] + 11 * (s["steals"] + s["blocks"]) - 8 * s["fouls"]
            parts.append(_part("Rebounds and defence", 20, raw, hustle, 3,
                               f"{_n(s['rebounds'], 'rebound')}, {_n(s['steals'], 'steal')}, {_n(s['blocks'], 'block')}, "
                               f"{_n(s['fouls'], 'foul')}."))
        if s["avg_speed"] is not None:
            per_min = s["avg_speed"] * 60
            parts.append(_part("Activity", 10, 45 + 0.45 * per_min, s["time_visible"], 30,
                               f"{per_min:.0f} m covered per minute on screen."))
    judged = s["mistakes"] + s["good_plays"]
    if judged:
        raw = 72 + 8 * s["good_plays"] - 10 * s["mistake_weight"]
        parts.append(_part("Decisions and details", 20, raw, judged, 3,
                           f"{_n(s['good_plays'], 'good play')}, {_n(s['mistakes'], 'mistake')} noted."))
    if not parts:
        return {"score": None, "letter": "–", "provisional": True, "parts": []}
    total = sum(p["weight"] for p in parts)
    score = sum(p["weight"] * p["score"] for p in parts) / total
    trust = sum(p["weight"] * p["confidence"] for p in parts) / total
    return {"score": round(score), "letter": letter(score), "provisional": trust < 0.6 or len(parts) < 2,
            "parts": parts}
