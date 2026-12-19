# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Player identity across track fragments, and replies whose boxes are out of place."""
import random

import numpy as np

from bball_ainalyst import tracking
from bball_ainalyst.motion import CameraTrack

FPS, STEP = 25.0, 12
KEYS = list(range(0, 1200, STEP))
CAM = CameraTrack(0, np.repeat(np.eye(3)[None], 1300, 0), np.zeros(1300, int), True)


def where(i, k):
    """Five look-alike players of team A and five of team B, each in his own area."""
    x = 110 + 200 * (i // 2) + 40 * np.sin(k / 150 + i)
    y = 250 + 260 * (i % 2) + 25 * np.cos(k / 200 + 2 * i)
    return [round(x - 15, 1), round(y - 90, 1), round(x + 15, 1), round(y, 1)]


def scene(seed=1):
    """Detections whose ids are mostly guesses, with players lost now and then."""
    rnd = random.Random(seed)
    dets, truth = {}, {}
    hidden = {i: [(a, a + rnd.choice([48, 72])) for a in rnd.sample(range(100, 1100), 3)] for i in range(10)}
    for k in KEYS:
        dets[k] = []
        for i in range(10):
            if any(a <= k < b for a, b in hidden[i]):
                continue
            team = "A" if i < 5 else "B"
            same_team = [f"P{j + 1}" for j in range(10) if (j < 5) == (i < 5)]
            pid = f"P{i + 1}" if rnd.random() < 0.3 else rnd.choice(same_team + [""])
            number = str(10 + i) if team == "B" and rnd.random() < 0.3 else ""
            truth[(k, len(dets[k]))] = f"P{i + 1}"
            dets[k].append({"id": pid, "team": team, "number": number, "box": where(i, k), "has_ball": False,
                            "action": "running"})
    return dets, truth


def roster():
    return [{"id": f"P{i + 1}", "team": "A" if i < 5 else "B", "number": "" if i < 5 else str(10 + i), "name": "",
             "description": "light blue" if i < 5 else "maroon"} for i in range(10)]


def flow(dets):
    return {k: [[d["box"]] * (STEP + 1) for d in v] for k, v in dets.items()}


def test_each_player_keeps_one_id_through_hidden_spells():
    dets, truth = scene()
    tracks = tracking.link(KEYS, dets, flow(dets), CAM, FPS)
    assert len(tracks) > 10  # the hidden spells break the tracks
    players = tracking.identify(tracks, roster(), dets, CAM, FPS)
    assert len(players) == 10
    found = set()
    for p in players:
        seen = {truth[key] for t in p["tracks"] for key in t.keys}
        assert len(seen) == 1, (p["id"], seen)  # one person under one id from start to end
        found |= seen
        if p["team"] == "B":  # the jersey numbers tie the ids to the setup's
            assert seen == {p["id"]}
    assert len(found) == 10


def test_a_reply_with_stretched_boxes_is_put_back():
    dets, _ = scene(2)
    good = {k: [list(d["box"]) for d in v] for k, v in dets.items()}
    bad = KEYS[40:46]  # one request of six images
    for k in bad:
        for d in dets[k]:
            x1, y1, x2, y2 = d["box"]
            d["box"] = [0.9 * x1 + 30, 1.6 * y1 - 60, 0.9 * x2 + 30, 1.6 * y2 - 60]
    fixed = tracking.repair_runs(KEYS, dets, CAM, FPS, 576)
    assert len(fixed) == 1 and fixed[0]["from"] == bad[0] / FPS and fixed[0]["to"] == bad[-1] / FPS
    for k in bad:
        for d, g in zip(dets[k], good[k]):
            assert np.abs(np.array(d["box"]) - g).max() < 2
    assert tracking.repair_runs(KEYS, dets, CAM, FPS, 576) == []  # nothing left to change


def test_good_detections_are_left_alone():
    dets, _ = scene(3)
    before = {k: [list(d["box"]) for d in v] for k, v in dets.items()}
    assert tracking.repair_runs(KEYS, dets, CAM, FPS, 576) == []
    assert {k: [d["box"] for d in v] for k, v in dets.items()} == before
