"""Runtime setup for Colab (or any Linux box): Ollama server, models, Drive data folder."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import urlparse
from urllib.request import urlopen

from newsbot.config import get_settings


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        return False


def _healthy(host: str) -> bool:
    try:
        with urlopen(host.rstrip("/") + "/api/version", timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def start_ollama(*, install: bool = True, log_path: str | Path = "/tmp/ollama.log", wait: float = 60) -> str:
    """Install (if needed) and start ``ollama serve`` on the configured host; return the host."""
    cfg = get_settings().llm
    if cfg.backend != "ollama":
        return cfg.host
    if _healthy(cfg.host):
        return cfg.host
    if shutil.which("ollama") is None:
        if not install:
            raise RuntimeError("Ollama is not installed")
        subprocess.run("(command -v zstd || apt-get install -y -qq zstd) >/dev/null 2>&1; "
                       "curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
    parsed = urlparse(cfg.host)
    env = {**os.environ, "OLLAMA_HOST": f"{parsed.hostname}:{parsed.port or 11434}",
           "OLLAMA_KEEP_ALIVE": cfg.keep_alive}
    with open(log_path, "ab") as log:
        subprocess.Popen(["ollama", "serve"], stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    deadline = time.time() + wait
    while time.time() < deadline:
        if _healthy(cfg.host):
            return cfg.host
        time.sleep(1)
    raise RuntimeError(f"Ollama did not start; see {log_path}")


def pull_models(*models: str) -> None:
    """Download Ollama models that are not present yet (defaults: the chat model)."""
    import ollama

    settings = get_settings()
    if settings.llm.backend != "ollama":
        return
    client = ollama.Client(host=settings.llm.host)
    have = {m.model for m in client.list().models}
    for name in dict.fromkeys(m for m in (models or (settings.llm.model,)) if m):
        if name in have or f"{name}:latest" in have:
            continue
        print(f"Pulling {name} ...", flush=True)
        last = ""
        for progress in client.pull(name, stream=True):
            status = progress.status or ""
            if status != last:
                print(f"  {status}", flush=True)
                last = status


def unload_ollama_models() -> None:
    """Free GPU memory held by Ollama (e.g. before building the index on a small GPU)."""
    import ollama

    settings = get_settings()
    if settings.llm.backend != "ollama" or not _healthy(settings.llm.host):
        return
    client = ollama.Client(host=settings.llm.host)
    for running in client.ps().models:
        client.generate(model=running.model, prompt="", keep_alive=0)


def mount_drive(folder: str = "/content/drive/MyDrive/newsbot") -> Path:
    """Mount Google Drive in Colab and point ``paths.data_root`` at ``folder``."""
    from google.colab import drive

    drive.mount("/content/drive")
    Path(folder).mkdir(parents=True, exist_ok=True)
    os.environ["NEWSBOT_DATA_ROOT"] = folder
    get_settings.cache_clear()
    return Path(folder)
