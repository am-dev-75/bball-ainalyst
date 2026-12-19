# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Local web server: the API behind the UI, plus background jobs."""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from . import analysis, config, export as exporter, pipeline, report as report_page, video
from .checkpoints import Checkpoints
from .court import SPECS, landmarks
from .keepawake import awake
from .providers import PROVIDERS, ProviderConfig, ProviderError, create_provider
from .providers.session import Cancelled, InferenceSession, price_for
from .runlog import RunLog

WEB = Path(__file__).parent / "web"


class Job:
    def __init__(self, kind: str):
        self.kind, self.stage, self.fraction = kind, "Starting", 0.0
        self.error, self.done, self.cancel = "", False, threading.Event()
        self.session: InferenceSession | None = None
        self.log: RunLog | None = None

    def progress(self, stage: str, fraction: float):
        if self.log and stage != self.stage:
            self.log(stage)
        self.stage, self.fraction = stage, fraction

    def public(self) -> dict:
        return {"kind": self.kind, "stage": self.stage, "fraction": round(self.fraction, 3), "error": self.error,
                "done": self.done, "usage": self.session.summary() if self.session else None,
                "log": self.log.name if self.log else None}


class Store:
    """One folder per project: proxy.mp4, project.json, raw.json, camera.npz."""

    def __init__(self):
        self.root = config.data_dir() / "projects"
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.jobs: dict[str, Job] = {}
        self.results: dict[str, dict] = {}
        # Coaching reports being written: (project, player) -> {began, error}. They take a minute or
        # more, longer than a browser keeps one request open, so they run apart and are polled.
        self.writing: dict[tuple[str, str], dict] = {}

    def folder(self, pid: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{12}", pid) or not (self.root / pid / "project.json").exists():
            raise HTTPException(404, "Project not found")
        return self.root / pid

    def read(self, pid: str) -> dict:
        return json.loads((self.folder(pid) / "project.json").read_text("utf-8"))

    def write(self, pid: str, meta: dict) -> None:
        path = self.root / pid / "project.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=1), "utf-8")
        tmp.replace(path)

    def change(self, pid: str, fn) -> dict:
        with self.lock:
            meta = self.read(pid)
            fn(meta)
            self.write(pid, meta)
            return meta

    def result(self, pid: str) -> dict | None:
        with self.lock:
            if pid not in self.results:
                raw = pipeline.load_raw(self.folder(pid))
                if raw is None:
                    return None
                self.results[pid] = analysis.build(raw, self.read(pid)["edits"])
            return self.results[pid]

    def busy(self, pid: str) -> bool:
        j = self.jobs.get(pid)
        return bool(j and not j.done)

    def start(self, pid: str, kind: str, work) -> Job:
        with self.lock:
            if self.busy(pid):
                raise HTTPException(409, "This video is already being processed")
            job = self.jobs[pid] = Job(kind)

        def run():
            try:
                with awake:  # hours of work must not stop because the computer went to sleep
                    work(job)
            except Cancelled:
                job.error = "The video export was stopped." if kind == "video" else \
                    "Cancelled. Finished requests are cached, so a new run continues from here."
            except (ProviderError, video.VideoError) as e:
                job.error = str(e)
            except Exception as e:
                traceback.print_exc()
                job.error = f"Unexpected error: {type(e).__name__}: {e}"
            finally:
                job.done = True

        threading.Thread(target=run, daemon=True).start()
        return job


def create_app(allowed_hosts: tuple[str, ...] = ("localhost", "127.0.0.1", "[::1]")) -> FastAPI:
    on_start = []

    @asynccontextmanager
    async def lifespan(_):
        for hook in on_start:
            hook()
        yield

    app = FastAPI(title="Bball AInalyst", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    store = Store()
    app.state.store = store

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # Other web sites must not be able to drive this server through the browser.
        host = re.sub(r":\d+$", "", request.headers.get("host", ""))
        origin = request.headers.get("origin")
        if "*" not in allowed_hosts and host not in allowed_hosts:
            return JSONResponse({"detail": "Host not allowed"}, 403)
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Origin not allowed"}, 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(ProviderError)
    async def provider_error(_, e):
        return JSONResponse({"detail": str(e)}, 400)

    # --- settings ---

    @app.get("/api/settings")
    def get_settings():
        return config.public(config.load())

    @app.put("/api/settings")
    def put_settings(patch: dict):
        kinds = {p.get("kind") for p in patch.get("providers", [])}
        if kinds - set(PROVIDERS):
            raise HTTPException(400, "Unknown provider type")
        limits = {"sample_fps": (0.5, 10), "frames_per_request": (1, 20), "image_edge": (512, 2560), "max_cost": (0, 1000)}
        for k, (lo, hi) in limits.items():
            if k in patch and not (isinstance(patch[k], (int, float)) and lo <= patch[k] <= hi):
                raise HTTPException(400, f"{k} must be between {lo} and {hi}")
        for p in patch.get("providers", []):
            p["concurrency"] = min(16, max(1, int(p.get("concurrency") or 1)))
            if p.get("base_url") and urlsplit(p["base_url"]).scheme not in ("http", "https"):
                raise HTTPException(400, "The server address must start with http:// or https://")
        return config.public(config.update(patch))

    @app.get("/api/providers/{provider_id}/models")
    def models(provider_id: str):
        try:
            c = config.provider_config(config.load(), provider_id)
        except KeyError:
            raise HTTPException(404, "Provider not found")
        found = PROVIDERS[c.kind](ProviderConfig(**{**c.__dict__, "model": c.model or "-"})).list_models()
        with store.lock:
            s = config.load()
            s["listed_prices"][provider_id] = {m.id: m.price for m in found if m.price}
            config.save(s)
        return {"models": [{"id": m.id, "price": price(s, m.id, provider_id)} for m in found]}

    def price(settings, model, provider_id=None):
        listed = settings["listed_prices"].get(provider_id or settings["active"], {})
        return price_for(model, {**listed, **settings["prices"]})

    # --- projects ---

    def summary(meta: dict) -> dict:
        job = store.jobs.get(meta["id"])
        return {**{k: meta[k] for k in ("id", "name", "created", "video")},
                "analysed": (store.root / meta["id"] / "raw.json").exists(), "job": job.public() if job else None}

    @app.get("/api/projects")
    def projects():
        metas = [json.loads(p.read_text("utf-8")) for p in store.root.glob("*/project.json")]
        return [summary(m) for m in sorted(metas, key=lambda m: -m["created"])]

    def create(name: str) -> tuple[str, Path]:
        pid = uuid.uuid4().hex[:12]
        folder = store.root / pid
        folder.mkdir()
        store.write(pid, {"id": pid, "name": name, "created": time.time(), "video": None, "range": None,
                          "edits": {}, "reports": {}, "runs": []})
        return pid, folder

    def convert(pid: str, src: Path, remove: bool):
        def work(job: Job):
            try:
                info = video.make_proxy(src, store.root / pid / "proxy.mp4", lambda f: job.progress("Preparing video", f))
            finally:
                if remove:
                    src.unlink(missing_ok=True)
            v = {"width": info.width, "height": info.height, "fps": info.fps, "frames": info.frames,
                 "duration": round(info.duration, 2)}
            store.change(pid, lambda m: m.update(video=v, range=[0, v["duration"]]))

        store.start(pid, "import", work)

    @app.post("/api/projects/upload")
    async def upload(request: Request, name: str):
        pid, folder = create(Path(name).name[:120] or "Video")
        dst = folder / "upload.bin"
        with dst.open("wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        convert(pid, dst, True)
        return summary(store.read(pid))

    @app.post("/api/projects/open")
    def open_path(body: dict):
        src = Path(str(body.get("path", "")).strip().strip('"')).expanduser()
        if not src.is_file():
            raise HTTPException(400, "No file at that path")
        pid, _ = create(src.name)
        convert(pid, src, False)
        return summary(store.read(pid))

    @app.delete("/api/projects/{pid}")
    def delete(pid: str):
        folder = store.folder(pid)
        if store.busy(pid):
            raise HTTPException(409, "Stop the running job first")
        shutil.rmtree(folder)
        store.results.pop(pid, None)
        store.jobs.pop(pid, None)
        return {"ok": True}

    def spent(runs: list[dict]) -> dict:
        known = [r["cost_usd"] for r in runs if r.get("cost_usd") is not None]
        return {"runs": len(runs), "cost_usd": sum(known), "complete": len(known) == len(runs)}

    @app.get("/api/projects/{pid}")
    def project(pid: str):
        meta = store.read(pid)
        analysed = (store.folder(pid) / "raw.json").exists()
        # Before the first analysis the whole video is offered; after it, the part analysed.
        whole = [0, meta["video"]["duration"]] if meta["video"] else meta["range"]
        return {**summary(meta), "range": meta["range"] if analysed else whole, "reports": meta["reports"],
                "writing": {pl: w["began"] for (p, pl), w in store.writing.items() if p == pid and not w["done"]},
                "video_export": (store.folder(pid) / "annotated.mp4").exists(),
                "edited_players": list(meta["edits"].get("players", {})),
                "updated_video": bool(meta.get("updated_video")) and not analysed,
                "run": next((r for r in reversed(meta["runs"]) if r.get("finished", True)), None),
                "spent": spent(meta["runs"]),
                "result": store.result(pid) if meta["video"] else None}

    @app.get("/api/projects/{pid}/job")
    def job_status(pid: str):
        store.folder(pid)
        j = store.jobs.get(pid)
        return j.public() if j else None

    @app.get("/api/projects/{pid}/logs/{name}")
    def run_log(pid: str, name: str):
        path = store.folder(pid) / "logs" / name
        if not re.fullmatch(r"[0-9-]+-[a-z]+\.log", name) or not path.is_file():
            raise HTTPException(404, "No such log")
        return PlainTextResponse(path.read_text("utf-8", errors="replace"))

    @app.get("/api/projects/{pid}/video")
    def get_video(pid: str):
        return FileResponse(store.folder(pid) / "proxy.mp4", media_type="video/mp4")

    @app.get("/api/courts")
    def courts():
        return {k: {"name": s.name, "length": s.length, "width": s.width,
                    "landmarks": {n: p for n, p in landmarks(s).items() if not n.endswith("rim_center")},
                    "lines": [[[float(x), float(y)] for x, y in l] for l in analysis.court_lines(s)]}
                for k, s in SPECS.items()}

    # --- analysis ---

    def bounds(meta: dict, rng) -> tuple[int, int]:
        v = meta["video"]
        if not v:
            raise HTTPException(409, "The video is still being prepared")
        try:
            t0, t1 = (float(x) for x in rng)
        except (TypeError, ValueError):
            raise HTTPException(400, "Choose a start and an end")
        a, b = max(0, round(t0 * v["fps"])), min(v["frames"], round(t1 * v["fps"]))
        if b - a < v["fps"]:
            raise HTTPException(400, "Choose at least one second of video")
        return a, b

    @app.post("/api/projects/{pid}/estimate")
    def estimate(pid: str, body: dict):
        meta, s = store.read(pid), config.load()
        a, b = bounds(meta, body.get("range"))
        c = config.provider_config(s)
        # Sizing needs no credentials, so a missing key does not hide the estimate.
        provider = create_provider(ProviderConfig(**{**c.__dict__, "api_key": c.api_key or "estimate"}))
        info = video.VideoInfo(meta["video"]["width"], meta["video"]["height"], meta["video"]["fps"], meta["video"]["frames"])
        return {**pipeline.estimate(provider, info, a, b, s, price(s, c.model)), "provider": c.name, "model": c.model,
                "base_url": c.base_url, "max_cost": s["max_cost"],
                "coords_doubt": c.kind == "openai_compatible" and c.coords == "pixel" and config.usual_coords(c.model) != "pixel"}

    @app.post("/api/projects/{pid}/analyze")
    def analyze(pid: str, body: dict):
        a, b = bounds(store.read(pid), body.get("range"))
        return start_analysis(pid, a, b).public()

    def start_analysis(pid: str, a: int, b: int, resumed: bool = False) -> Job:
        meta, s = store.read(pid), config.load()
        provider = create_provider(config.provider_config(s))
        folder = store.folder(pid)

        def work(job: Job):
            job.log = log = RunLog(folder / "logs", "analysis")
            fps = (meta.get("video") or {}).get("fps") or 1
            log(f"Analysis of {a / fps:.1f}-{b / fps:.1f} s with {provider.config.name}, model {provider.config.model}; "
                + ", ".join(f"{k} {s.get(k)}" for k in ("sample_fps", "frames_per_request", "image_edge", "max_cost"))
                + f", concurrency {provider.config.concurrency}, coordinates {provider.config.coords}")
            if resumed:
                log("Resumed by itself: the app had stopped during this analysis")
                job.progress("Resuming the analysis that was interrupted", 0)
            # Marked until the run ends in any way the app sees. A mark left behind means the
            # app itself stopped (closed, crashed, computer restarted): it resumes on next start.
            store.change(pid, lambda m: m.update(pending={"range": [a, b]}))
            try:
                analyse(job)
            except Cancelled:
                log("Stopped by the user")
                raise
            except BaseException as e:
                log(f"Stopped by an error: {type(e).__name__}: {e}")
                raise
            finally:
                store.change(pid, lambda m: m.pop("pending", None))

        def analyse(job: Job):
            pieces = Checkpoints(folder, a, b)
            pieces.begin()
            job.session = InferenceSession(provider, config.data_dir() / "cache", price(s, provider.config.model),
                                           s["max_cost"] or None, job.cancel)
            job.session.log = job.log
            began, finished = time.time(), False

            def note(m):  # stopped runs cost money too
                use = {k: v for k, v in job.session.summary().items()
                       if k not in ("paused_s", "pause_reason", "unavailable_s", "parallel", "waiting", "waiting_s",
                                    "receiving_tokens")}
                m["runs"].append({"time": time.time(), "seconds": round(time.time() - began), "finished": finished,
                                  "log": job.log.name, **use})

            try:
                raw = pipeline.Pipeline(folder / "proxy.mp4", job.session, s, a, b, meta["edits"], job.progress,
                                        pieces).run()
                finished = True
            finally:
                store.change(pid, note)
            job.progress("Calculating statistics", 1)
            with store.lock:
                pipeline.save_raw(raw, folder)
                (folder / "annotated.mp4").unlink(missing_ok=True)  # it shows the old results
                store.results.pop(pid, None)
                store.change(pid, lambda m: m.update(reports={}, range=[a / raw.fps, b / raw.fps]))
                store.result(pid)
            if not raw.gaps:  # kept otherwise, so trying the missing parts again redoes no local work
                pieces.clear()
            u = job.session.summary()
            job.log(f"Finished: {u['calls']} requests, {u['cached_calls']} from cache, "
                    f"{u['input_tokens'] + u['output_tokens']} tokens, cost "
                    + (f"${u['cost_usd']:.3f}" if u["cost_usd"] is not None else "unknown")
                    + f"; {len(raw.gaps)} part{'' if len(raw.gaps) == 1 else 's'} left out")

        return store.start(pid, "analysis", work)

    def update_proxy(pid: str):
        """Remake a proxy from before square pixels and a zero start. The browser showed such a
        video wider, or some frames later, than the analysis read it: results and court points
        from it do not match the picture, so they are cleared and the video is analysed again."""
        folder = store.folder(pid)

        def work(job: Job):
            old, new = folder / "proxy.mp4", folder / "proxy.new.mp4"
            info = video.make_proxy(old, new, lambda f: job.progress("Updating the video so the picture and the analysis match", f))
            with store.lock:
                new.replace(old)
                for name in ("raw.json", "camera.npz", "annotated.mp4"):
                    (folder / name).unlink(missing_ok=True)
                shutil.rmtree(folder / "work", ignore_errors=True)
                store.results.pop(pid, None)
                v = {"width": info.width, "height": info.height, "fps": info.fps, "frames": info.frames,
                     "duration": round(info.duration, 2)}

                def change(m):
                    m.update(video=v, range=[0, v["duration"]], reports={}, updated_video=True)
                    m["edits"].pop("calibration", None)
                    m.pop("pending", None)
                store.change(pid, change)

        store.start(pid, "import", work)

    def resume_interrupted():
        for path in store.root.glob("*/project.json"):
            try:
                meta = json.loads(path.read_text("utf-8"))
                if not meta.get("video"):
                    continue
                if not video.proxy_is_current(path.parent / "proxy.mp4"):
                    update_proxy(meta["id"])
                elif meta.get("pending"):
                    start_analysis(meta["id"], *meta["pending"]["range"], resumed=True)
            except Exception:  # one broken project must not keep the others from resuming
                traceback.print_exc()

    on_start.append(resume_interrupted)

    @app.post("/api/projects/{pid}/cancel")
    def cancel(pid: str):
        store.folder(pid)
        if j := store.jobs.get(pid):
            j.cancel.set()
        return {"ok": True}

    @app.patch("/api/projects/{pid}/edits")
    def edit(pid: str, body: dict):
        """Merge corrections: calibration, players[id], shots[key]. null resets an entry."""
        if store.busy(pid):
            raise HTTPException(409, "Wait for the analysis to finish")
        if set(body) - {"calibration", "players", "shots"}:
            raise HTTPException(400, "Unknown correction")
        with store.lock:
            before = store.read(pid)

            def apply(meta):
                e = meta["edits"]
                if "calibration" in body:
                    if body["calibration"] is None:
                        e.pop("calibration", None)
                    else:
                        e["calibration"] = {**e.get("calibration", {}), **body["calibration"]}
                for group in ("players", "shots"):
                    for key, change in (body.get(group) or {}).items():
                        if change is None:
                            e.get(group, {}).pop(key, None)
                        else:
                            e.setdefault(group, {}).setdefault(key, {}).update(change)
                meta["reports"] = {}

            store.change(pid, apply)
            store.results.pop(pid, None)
            try:
                result = store.result(pid)
                (store.folder(pid) / "annotated.mp4").unlink(missing_ok=True)  # it shows the old results
                return {"result": result}
            except Exception as err:
                store.write(pid, before)
                store.results.pop(pid, None)
                raise HTTPException(400, f"That correction could not be applied: {err}")

    @app.get("/api/projects/{pid}/court-overlay")
    def overlay(pid: str, frame: int):
        raw = pipeline.load_raw(store.folder(pid))
        if raw is None:
            return {"lines": []}
        return {"lines": analysis.Calibration(store.read(pid)["edits"], raw).grid(frame)}

    @app.post("/api/projects/{pid}/players/{player}/report", status_code=202)
    def report(pid: str, player: str):
        result, s = store.result(pid), config.load()
        if not result or player not in {p["id"] for p in result["players"]}:
            raise HTTPException(404, "Player not found")
        key = (pid, player)
        with store.lock:
            if key in store.writing and not store.writing[key]["done"]:
                return report_status(pid, player)  # already on its way
            state = store.writing[key] = {"began": time.time(), "done": False, "error": ""}
        provider = create_provider(config.provider_config(s))
        session = InferenceSession(provider, config.data_dir() / "cache", price(s, provider.config.model))

        def work():
            try:
                out = {**pipeline.player_report(session, result, player), "usage": session.summary(), "time": time.time()}
                with store.lock:
                    if store.result(pid) is result:  # else a correction came in meanwhile: these numbers are old
                        store.change(pid, lambda m: m["reports"].update({player: out}))
                    else:
                        state["error"] = "The statistics changed while the report was being written. Write it again."
            except ProviderError as e:
                state["error"] = str(e)
            except Exception as e:
                traceback.print_exc()
                state["error"] = f"Unexpected error: {type(e).__name__}: {e}"
            finally:
                state["done"] = True

        threading.Thread(target=work, daemon=True).start()
        return report_status(pid, player)

    @app.get("/api/projects/{pid}/players/{player}/report")
    def report_status(pid: str, player: str):
        w = store.writing.get((pid, player))
        return {"writing": bool(w and not w["done"]), "seconds": round(time.time() - w["began"]) if w else 0,
                "error": w["error"] if w else "", "report": store.read(pid)["reports"].get(player)}

    @app.get("/api/projects/{pid}/players/{player}/report.html")
    def report_file(pid: str, player: str, download: bool = False):
        meta, result = store.read(pid), store.result(pid)
        written = meta["reports"].get(player)
        if not result or not written or player not in {p["id"] for p in result["players"]}:
            raise HTTPException(404, "Write the coaching report first")
        video_name = Path(meta["name"]).stem
        day = time.strftime("%Y-%m-%d", time.localtime(written.get("time", time.time())))
        p = next(p for p in result["players"] if p["id"] == player)
        safe = re.sub(r"[^\w.-]+", "_", f"{video_name}_{p['name'] or p['number'] or player}_report", flags=re.ASCII)
        head = {"Content-Disposition": f'attachment; filename="{safe}.html"'} if download else {}
        return Response(report_page.page(result, player, written, video_name, day), media_type="text/html", headers=head)

    @app.post("/api/projects/{pid}/video-export")
    def export_video(pid: str, body: dict):
        result, folder = store.result(pid), store.folder(pid)
        if not result:
            raise HTTPException(404, "Nothing analysed yet")
        options = {k for k in exporter.OPTIONS if body.get(k)}
        if not options:
            raise HTTPException(400, "Choose at least one thing to draw")
        highlight = {str(p) for p in body.get("highlight", [])}
        cal = analysis.Calibration(store.read(pid)["edits"], pipeline.load_raw(folder))

        def work(job: Job):
            def check():
                if job.cancel.is_set():
                    raise Cancelled
            job.progress("Drawing the video", 0)
            exporter.render(folder / "proxy.mp4", result, options, highlight, cal.grid, folder / "annotated.mp4",
                            lambda f: job.progress("Drawing the video", f), check)

        return store.start(pid, "video", work).public()

    @app.get("/api/projects/{pid}/export.mp4")
    def download_video(pid: str):
        path = store.folder(pid) / "annotated.mp4"
        if not path.exists():
            raise HTTPException(404, "Export the video first")
        return FileResponse(path, media_type="video/mp4", filename=Path(store.read(pid)["name"]).stem + "_analysed.mp4")

    @app.get("/api/projects/{pid}/export.{kind}")
    def export(pid: str, kind: str):
        result, name = store.result(pid), Path(store.read(pid)["name"]).stem
        if not result:
            raise HTTPException(404, "Nothing analysed yet")
        safe = re.sub(r"[^\w.-]+", "_", name, flags=re.ASCII) or "analysis"
        head = {"Content-Disposition": f'attachment; filename="{safe}.{kind}"'}
        if kind == "json":
            result = {**result, "reports": store.read(pid)["reports"]}
            return Response(json.dumps(result, indent=1), media_type="application/json", headers=head)
        if kind != "csv":
            raise HTTPException(404, "Unknown format")
        rows = []
        for p in result["players"]:
            row = {k: p[k] for k in ("id", "name", "number", "team")}
            row.update(grade=p["grade"]["letter"], score=p["grade"]["score"])
            for k, v in p["stats"].items():
                if isinstance(v, dict) and set(v) == {"made", "attempts", "pct"}:
                    row.update({f"{k}_{q}": x for q, x in v.items()})
                elif not isinstance(v, dict):
                    row[k] = v
            rows.append({k: ("'" + v if isinstance(v, str) and v[:1] in "=+-@" else v) for k, v in row.items()})
        out = io.StringIO()
        if rows:
            w = csv.DictWriter(out, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        return Response("﻿" + out.getvalue(), media_type="text/csv", headers=head)

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
