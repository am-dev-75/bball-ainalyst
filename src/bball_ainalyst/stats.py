# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Shot list, event list and per-player statistics. None means "not measurable"."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .court import is_three, rim_position, zone
from .shots import measure_arc

# Average points per attempt by zone, used to judge shot choice. Rounded,
# typical values for organised basketball, not tied to one league.
EXPECTED = {"at the rim": 1.2, "paint": 0.85, "mid-range": 0.8, "corner three": 1.1, "above-the-break three": 1.0}
SPRINT = 5.0  # m/s


def collect(scene) -> tuple[list[dict], list[dict]]:
    raw, cal, fps = scene.raw, scene.cal, scene.raw.fps
    known = {p["id"] for p in scene.players}
    alias = {m: p["id"] for p in scene.players for m in p.get("merged", [])}
    who = lambda pid: alias.get(pid, pid) if alias.get(pid, pid) in known else ""
    shot_edits = scene.edits.get("shots") or {}
    shots = []
    for a in scene.attempts:
        v = raw.verdicts.get(a["key"]) or {}
        if v and not v["is_shot"]:
            continue
        model, local = v.get("result", "unclear"), a["local_result"]
        result = model if model != "unclear" else local
        shots.append(_shot(scene, a["key"], a["release"] if a["release"] is not None else a["frame"], a["frame"],
                           who(a["player"]), result, a["side"], v, attempt=a,
                           disputed=model != "unclear" and local != "unclear" and model != local))
    for e in raw.events:  # shots the local tracker missed, e.g. rim out of view
        if e["type"] in ("shot_made", "shot_missed"):
            n = round(e["time"] * fps)
            if any(abs(s["time"] - e["time"]) < 2.0 or abs(s["rim_time"] - e["time"]) < 1.5 for s in shots):
                continue
            pid = who(e["player"])
            pos = scene.position_near(pid, n)
            side = "left" if pos is None or pos[0] < cal.spec.length / 2 else "right"
            shots.append(_shot(scene, f"model@{e['time']:.1f}", n, n, pid,
                               "made" if e["type"] == "shot_made" else "missed", side, {},
                               points_hint=e["points"], note=e["detail"]))
    for s in shots:
        e = shot_edits.get(s["key"]) or {}
        if "result" in e:
            s.update(result=e["result"], disputed=False, edited=True)
        if "player" in e:
            s.update(player=e["player"] if e["player"] in known else "", edited=True)
        s["deleted"] = bool(e.get("deleted"))
        s["points"] = s["value"] if s["result"] == "made" else 0
    shots = sorted((s for s in shots if not s.pop("deleted")), key=lambda s: s["time"])

    events = []
    for e in raw.events:
        if e["type"] in ("shot_made", "shot_missed"):
            continue
        events.append({"time": round(e["time"], 2), "type": e["type"], "player": who(e["player"]),
                       "other_player": who(e["other_player"]), "title": e["title"], "detail": e["detail"],
                       "severity": e["severity"], "source": "model"})
    for s in shots:
        for p in (e for e in events if e["type"] == "pass" and s["player"] and e["other_player"] == s["player"]):
            if 0 <= s["time"] - p["time"] < 3.0 and s["result"] == "made":
                p["assist"] = True
        arc = s["arc"]
        if arc and arc["entry_angle"] < 38:
            events.append({"time": s["time"], "type": "mistake", "player": s["player"], "other_player": "",
                           "title": "Flat shot", "severity": "medium", "source": "measured",
                           "detail": f"The ball came down at {arc['entry_angle']:.0f}°. Around 45° gives it a visibly "
                                     "larger opening at the rim, so aim for a higher arc."})
    return shots, sorted(events, key=lambda e: e["time"])


def _shot(scene, key, release, frame, pid, result, side, v, attempt=None, disputed=False, points_hint=0, note=""):
    raw, cal, fps = scene.raw, scene.cal, scene.raw.fps
    pos = scene.position_near(pid, release) if pid else None
    kind = v.get("shot_type", "")
    z = dist = None
    if pos:
        rim = rim_position(cal.spec, side)
        dist = round(math.hypot(pos[0] - rim[0], pos[1] - rim[1]), 2)
        z = zone(cal.spec, *pos, side)
    if kind == "free_throw":
        value = 1
    elif pos:
        value = 3 if is_three(cal.spec, *pos, side) else 2
    else:
        value = points_hint or 2
    nearest = None
    if pos:
        me = next(p for p in scene.players if p["id"] == pid)
        gaps = [math.dist(pos, q) for p in scene.players if p["team"] != me["team"] and p["team"] and me["team"]
                if (q := scene.position_near(p["id"], release, 0.1))]
        nearest = round(min(gaps), 1) if gaps else None
    arc = measure_arc(attempt, raw.flights, raw.cam, cal.camera_at, cal.spec, pos, fps) if attempt else None
    return {"key": key, "time": round(release / fps, 2), "rim_time": round(frame / fps, 2), "player": pid,
            "result": result, "value": value, "side": side, "type": kind, "zone": z, "distance": dist,
            "court": [round(c, 2) for c in pos] if pos else None, "defender_distance": nearest,
            "contest": v.get("contest", ""), "evidence": v.get("evidence", note),
            "form_issues": [f for f in v.get("form_issues", []) if f != "none_visible"],
            "form_note": v.get("form_note", ""), "arc": arc, "disputed": disputed, "edited": False}


def _movement(path: dict[int, tuple[float, float]], fps: float) -> dict:
    frames = sorted(path)
    if len(frames) < fps:
        return dict.fromkeys(("distance_m", "avg_speed", "top_speed", "sprints", "sprint_m"))
    step = max(1, round(fps / 5))
    total = sprint_m = moving_time = 0.0
    sprints, in_sprint, speeds = 0, False, []
    for a, b in zip(frames, frames[step:]):
        if b - a != step:
            in_sprint = False
            continue
        v = math.dist(path[a], path[b]) / (step / fps)
        if v > 9.5:  # faster than any player: a tracking jump
            continue
        speeds.append(v)
        moving_time += 1 / fps
        if v > SPRINT:
            sprint_m += v / fps
            sprints += not in_sprint
        in_sprint = v > SPRINT
    if not speeds:
        return dict.fromkeys(("distance_m", "avg_speed", "top_speed", "sprints", "sprint_m"))
    # Distance uses half-second steps: long enough for box jitter to cancel out
    # without discarding a slow walk.
    half = max(1, round(fps / 2))
    for a, b in zip(frames, frames[half:]):
        if b - a == half and 0.1 < (d := math.dist(path[a], path[b])) < 9.5 / 2:
            total += d / half
    hold = max(1, round(0.4 * fps))  # top speed must be held for 0.4 s
    sustained = np.convolve(speeds, np.ones(hold) / hold, "valid") if len(speeds) >= hold else [np.mean(speeds)]
    return {"distance_m": round(total, 1), "avg_speed": round(total / moving_time, 2),
            "top_speed": round(float(np.max(sustained)), 1), "sprints": sprints, "sprint_m": round(sprint_m, 1)}


def _split(shots):
    made = sum(s["result"] == "made" for s in shots)
    return {"made": made, "attempts": len(shots), "pct": round(100 * made / len(shots), 1) if shots else None}


def _mean(values, digits=1):
    values = [v for v in values if v is not None]
    return round(float(np.mean(values)), digits) if values else None


def _spread(values):
    return round(float(np.std(values, ddof=1)), 1) if len(values) >= 3 else None


def player_stats(scene, shots, events) -> dict[str, dict]:
    raw, fps, spec = scene.raw, scene.raw.fps, scene.cal.spec
    keys = raw.keyframes
    interval = (keys[1] - keys[0]) / fps if len(keys) > 1 else 0
    out = {}
    for p in scene.players:
        pid = p["id"]
        path = scene.positions[pid]
        mine = [s for s in shots if s["player"] == pid and s["result"] != "unclear"]
        field = [s for s in mine if s["value"] > 1]
        arcs = [s["arc"] for s in mine if s["arc"]]
        ev = [e for e in events if e["player"] == pid]
        n = Counter(e["type"] for e in ev)
        held = [k for k in keys if scene.holder.get(k) == pid]
        order = [scene.holder[k] for k in keys if k in scene.holder]
        touches = sum(a == pid and (i == 0 or order[i - 1] != pid) for i, a in enumerate(order))
        actions = Counter(raw.dets[k][i]["action"] for t in p["tracks"] for k, i in t.keys)
        zones = {}
        if path:
            near = "left" if np.mean([q[0] for q in path.values()]) < spec.length / 2 else "right"
            count = Counter(zone(spec, *q, near) for q in path.values())
            zones = {z: round(100 * c / len(path), 1) for z, c in count.most_common()}
        made, att = sum(s["result"] == "made" for s in field), len(field)
        threes = [s for s in field if s["value"] == 3]
        points = sum(s["points"] for s in mine)
        streak = best = 0
        for s in field:
            streak = streak + 1 if s["result"] == "made" else 0
            best = max(best, streak)
        out[pid] = {
            "time_visible": round(len(scene.boxes[pid]) / fps, 1),
            "points": points, "fg": _split(field), "two": _split([s for s in field if s["value"] == 2]),
            "three": _split(threes), "ft": _split([s for s in mine if s["value"] == 1]),
            "efg": round(100 * (made + 0.5 * sum(s["result"] == "made" for s in threes)) / att, 1) if att else None,
            "points_per_shot": round(sum(s["points"] for s in field) / att, 2) if att else None,
            "expected_per_shot": _mean([EXPECTED.get(s["zone"]) for s in field], 2),
            "unclear_shots": sum(s["player"] == pid and s["result"] == "unclear" for s in shots),
            "best_streak": best,
            "by_zone": {z: _split([s for s in field if s["zone"] == z])
                        for z in EXPECTED if any(s["zone"] == z for s in field)},
            "by_type": {t: _split([s for s in field if s["type"] == t])
                        for t in sorted({s["type"] for s in field if s["type"]})},
            "shot_distance": _mean([s["distance"] for s in field]),
            "contested": _split([s for s in field if s["contest"] in ("light", "heavy")]),
            "open": _split([s for s in field if s["contest"] == "open"]),
            "arcs_measured": len(arcs),
            "release_angle": _mean([a["release_angle"] for a in arcs]),
            "release_angle_spread": _spread([a["release_angle"] for a in arcs]),
            "entry_angle": _mean([a["entry_angle"] for a in arcs]),
            "entry_angle_spread": _spread([a["entry_angle"] for a in arcs]),
            "release_height": _mean([a["release_height"] for a in arcs], 2),
            "peak_height": _mean([a["peak_height"] for a in arcs], 2),
            "release_speed": _mean([a["release_speed"] for a in arcs]),
            "form_issues": dict(Counter(f for s in mine for f in s["form_issues"]).most_common()),
            "form_checked": sum(bool(s["evidence"]) and not s["key"].startswith("model@") for s in mine),
            "passes": n["pass"], "assists": sum(bool(e.get("assist")) for e in ev),
            "passes_received": sum(e["type"] == "pass" and e["other_player"] == pid for e in events),
            "rebounds_offensive": n["rebound_offensive"], "rebounds_defensive": n["rebound_defensive"],
            "rebounds": n["rebound_offensive"] + n["rebound_defensive"],
            "steals": n["steal"], "blocks": n["block"], "turnovers": n["turnover"], "fouls": n["foul"],
            "screens": n["screen"], "mistakes": n["mistake"], "good_plays": n["good_play"],
            "mistake_weight": sum({"low": 0.5, "medium": 1, "high": 2}[e["severity"]]
                                  for e in ev if e["type"] == "mistake"),
            "touches": touches, "possession_s": round(len(held) * interval, 1),
            "seconds_per_touch": round(len(held) * interval / touches, 1) if touches else None,
            "actions": {a: round(100 * c / sum(actions.values()), 1) for a, c in actions.most_common()},
            "zones_time": zones, **_movement(path, fps),
        }
    return out


def team_stats(players: list[dict], shots: list[dict], events: list[dict]) -> dict[str, dict]:
    """The same figures for each team: its players' shots and events added up.
    Shots and events with no known player belong to no team and are left out."""
    out = {}
    for team in sorted({p["team"] for p in players if p["team"]}):
        ids = {p["id"] for p in players if p["team"] == team}
        mine = [s for s in shots if s["player"] in ids and s["result"] != "unclear"]
        field = [s for s in mine if s["value"] > 1]
        threes = [s for s in field if s["value"] == 3]
        made, att = sum(s["result"] == "made" for s in field), len(field)
        ev = [e for e in events if e["player"] in ids]
        n = Counter(e["type"] for e in ev)
        total = lambda k: round(sum(p["stats"][k] or 0 for p in players if p["id"] in ids), 1)
        top = max((p for p in players if p["id"] in ids), key=lambda p: p["stats"]["points"])
        out[team] = {
            "players": len(ids), "points": sum(s["points"] for s in mine),
            "fg": _split(field), "two": _split([s for s in field if s["value"] == 2]), "three": _split(threes),
            "ft": _split([s for s in mine if s["value"] == 1]),
            "efg": round(100 * (made + 0.5 * sum(s["result"] == "made" for s in threes)) / att, 1) if att else None,
            "points_per_shot": round(sum(s["points"] for s in field) / att, 2) if att else None,
            "by_zone": {z: _split([s for s in field if s["zone"] == z])
                        for z in EXPECTED if any(s["zone"] == z for s in field)},
            "contested": _split([s for s in field if s["contest"] in ("light", "heavy")]),
            "open": _split([s for s in field if s["contest"] == "open"]),
            "passes": n["pass"], "assists": sum(bool(e.get("assist")) for e in ev),
            "rebounds_offensive": n["rebound_offensive"], "rebounds_defensive": n["rebound_defensive"],
            "rebounds": n["rebound_offensive"] + n["rebound_defensive"],
            "steals": n["steal"], "blocks": n["block"], "turnovers": n["turnover"], "fouls": n["foul"],
            "screens": n["screen"], "mistakes": n["mistake"], "good_plays": n["good_play"],
            "possession_s": total("possession_s"), "distance_m": total("distance_m"),
            "top_scorer": top["id"] if top["stats"]["points"] else "",
        }
    return out
