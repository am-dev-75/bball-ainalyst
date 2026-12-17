# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Settings and API keys. Keys live in the user's config folder, never in the project."""
from __future__ import annotations

import ipaddress
import json
import os
import re
from dataclasses import asdict, fields
from pathlib import Path
from urllib.parse import urlsplit

import platformdirs

from .providers import ProviderConfig

APP = "bball-ainalyst"
ENV_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "openai_compatible": "BBALL_API_KEY"}


def data_dir() -> Path:
    p = Path(os.environ.get("BBALL_DATA_DIR") or platformdirs.user_data_dir(APP, appauthor=False))
    p.mkdir(parents=True, exist_ok=True)
    return p


def settings_path() -> Path:
    root = os.environ.get("BBALL_DATA_DIR")
    p = Path(root) if root else Path(platformdirs.user_config_dir(APP, appauthor=False))
    p.mkdir(parents=True, exist_ok=True)
    return p / "settings.json"


DEFAULTS = {
    "active": "anthropic",
    "providers": [
        {"id": "anthropic", "kind": "anthropic", "name": "Anthropic", "model": "claude-opus-5-5"},
        {"id": "openai", "kind": "openai", "name": "OpenAI", "model": "gpt-6.3-astra"},
        {"id": "gateway", "kind": "openai_compatible", "name": "AI gateway", "base_url": "https://openrouter.ai/api/v1"},
        {"id": "local", "kind": "openai_compatible", "name": "Local server",
         "base_url": "http://localhost:11434/v1", "concurrency": 1},
    ],
    "prices": {},  # set by hand: {"model": [input, output]} in USD per million tokens
    "listed_prices": {},  # read from the server: {provider id: {model: [input, output]}}
    "sample_fps": 2.0,
    "frames_per_request": 6,
    "image_edge": 1280,
    "max_cost": 3.0,
}


def load() -> dict:
    s = json.loads(json.dumps(DEFAULTS))
    path = settings_path()
    if path.exists():
        s.update(json.loads(path.read_text("utf-8")))
    return split_local(s)


def usual_coords(model: str) -> str:
    """The scale a model family normally uses for boxes."""
    m = model.lower()
    return "norm1000" if re.search(r"gemini|gemma|qwen", m) and not re.search(r"qwen-?2", m) else "pixel"


def is_local(url: str) -> bool:
    """This computer or the local network, as opposed to a service on the internet."""
    host = urlsplit(url).hostname or ""
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return "." not in host or host.endswith((".local", ".lan", ".home.arpa"))


def split_local(s: dict) -> dict:
    """Older settings had one entry for local servers and gateways. Sort it into the right one."""
    old = next((p for p in s["providers"] if p.get("name") == "Local or gateway"), None)
    if old is None:
        return s
    target = "local" if is_local(clean_url(old["kind"], old.get("base_url", ""))) else "gateway"
    fresh = json.loads(json.dumps([p for p in DEFAULTS["providers"] if p["id"] in ("gateway", "local")]))
    pair = [{**old, "id": target, "name": p["name"]} if p["id"] == target else p for p in fresh]
    s["providers"] = [p for p in s["providers"] if p is not old] + pair
    if s["active"] == old["id"]:
        s["active"] = target
    return s


def save(settings: dict) -> None:
    path = settings_path()
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    tmp.replace(path)


def clean_url(kind: str, url: str) -> str:
    """Complete a bare host name: people paste the site's address, the API is under /v1."""
    url = (url or "").strip().rstrip("/")
    parts = urlsplit(url)
    if parts.hostname in ("openrouter.ai", "www.openrouter.ai") and parts.path in ("", "/api", "/v1"):
        return "https://openrouter.ai/api/v1"
    return url + "/v1" if kind == "openai_compatible" and parts.netloc and not parts.path else url


def public(settings: dict) -> dict:
    """Settings as the browser may see them: says whether a key exists, never the key."""
    out = json.loads(json.dumps(settings))
    out.pop("listed_prices", None)
    for p in out["providers"]:
        stored = bool(p.pop("api_key", ""))
        env = ENV_KEYS.get(p["kind"], "")
        p["key_source"] = "saved" if stored else (f"${env}" if env and os.environ.get(env) else "")
    return out


def update(patch: dict) -> dict:
    """Merge a change from the browser. A missing api_key keeps the saved one; "" removes it."""
    s = load()
    old = {p["id"]: p for p in s["providers"]}
    allowed = {f.name for f in fields(ProviderConfig)}
    if "providers" in patch:
        merged = []
        for p in patch["providers"]:
            prev = old.get(p["id"], {})
            q = {k: v for k, v in p.items() if k in allowed}
            q["base_url"] = clean_url(q.get("kind", ""), q.get("base_url", ""))
            same_server = clean_url(prev.get("kind", ""), prev.get("base_url", "")) == q["base_url"] and prev.get("kind") == q.get("kind")
            # Never carry a saved key over to a different server.
            if "api_key" not in q and prev.get("api_key") and same_server:
                q["api_key"] = prev["api_key"]
            merged.append(asdict(ProviderConfig(**q)))
        s["providers"] = merged
    for k in DEFAULTS:
        if k != "providers" and k in patch:
            s[k] = patch[k]
    save(s)
    return s


def provider_config(settings: dict, provider_id: str | None = None) -> ProviderConfig:
    pid = provider_id or settings["active"]
    for p in settings["providers"]:
        if p["id"] == pid:
            c = ProviderConfig(**p)
            c.base_url = clean_url(c.kind, c.base_url)
            c.api_key = c.api_key or os.environ.get(ENV_KEYS.get(c.kind, ""), "")
            return c
    raise KeyError(pid)
