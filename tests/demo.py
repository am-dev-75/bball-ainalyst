# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Run the app on a computer-drawn game with a stand-in AI provider: no key, no cost.

    uv run python tests/demo.py

The stand-in knows the drawn game's answers, so this shows the interface, not real accuracy.
Everything is kept in a temporary folder that is deleted on exit.
"""
import os
import sys
import tempfile
from pathlib import Path

import synthetic as syn
import uvicorn
from fake_servers import serve

PORT = 8322

if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="bball-demo-") as tmp:
        os.environ["BBALL_DATA_DIR"] = str(Path(tmp) / "data")
        from bball_ainalyst import config
        from bball_ainalyst.server import create_app

        pan = "--pan" in sys.argv
        clip = Path(tmp) / "demo-game.mp4"
        syn.render(clip, pan)
        # --bad-rim: a model that misplaces the rim and cannot find it in a close-up either
        bad = {"rim_shift": (-70, 90), "closeup": False} if "--bad-rim" in sys.argv else {}
        # --flaky: a service that always fails on the frames around 13 s and on the first shot
        flaky = (lambda stage, labels: (stage == "track" and "t=13.00s" in "".join(labels))
                 or (stage == "shot" and "t=4." in "".join(labels))) if "--flaky" in sys.argv else None
        # --outage: the service refuses requests 8 to 40, as during an outage of a minute or so
        down = (lambda n: 503 if 8 <= n < 40 else None) if "--outage" in sys.argv else None
        _, url = serve(syn.Oracle(pan, noise=3.0, **bad), fail=flaky, down=down)
        config.save({**config.DEFAULTS, "active": "demo", "prices": {"stand-in": [1, 5]}, "providers": [
            {"id": "demo", "kind": "openai_compatible", "name": "Stand-in (demo)", "model": "stand-in", "base_url": url + "/v1"},
            *config.DEFAULTS["providers"]]})
        app = create_app()
        print(f"Demo at http://localhost:{PORT}  Open this file by path: {clip}", flush=True)
        uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
