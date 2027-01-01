"""Local-only controls for optional models. No client-supplied commands or paths."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import SecretStr

from secknow.answer.llm import LocalLlmClient
from secknow.api.schemas import LlmConfigRequest, SettingsDependency, StoreDependency
from secknow.config import RuntimeMode, Settings
from secknow.models.bge import model_directory_ready
from secknow.runtime import package_available
from secknow.stores.metadata import MetadataStore

ROOT = Path(__file__).resolve().parents[3]
EDGE_URL = "http://127.0.0.1:18780/v1"
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def local_control(request: Request) -> None:
    local = {"127.0.0.1", "::1", "localhost"}
    origin = request.headers.get("origin")
    if (
        not request.client
        or request.client.host not in local
        or request.url.hostname not in local
        or (origin and origin != str(request.base_url).rstrip("/"))
        or request.headers.get("sec-fetch-site") == "cross-site"
        or (request.method == "POST" and request.headers.get("x-secknow-setup") != "1")
    ):
        raise HTTPException(403, "请在本机打开设置页操作")


router = APIRouter(prefix="/api/setup", dependencies=[Depends(local_control)])


def configured_llm(
    settings: Settings, store: MetadataStore, draft: LlmConfigRequest | None = None
) -> Settings:
    saved = store.get_setting("llm_config", {})
    url = draft.base_url if draft else saved.get("base_url", settings.llm_base_url)
    model = draft.model if draft else saved.get("model", settings.llm_model)
    enabled = draft.enabled if draft else saved.get("enabled", settings.llm_enabled)
    key = ""
    if url == settings.llm_base_url:
        key = settings.llm_api_key.get_secret_value()
    if saved.get("base_url") == url:
        key = saved.get("key", key)
    if draft and draft.api_key is not None:
        key = draft.api_key
    return settings.model_copy(
        update={
            "mode": RuntimeMode.LLM
            if settings.mode != RuntimeMode.STRICT_LEXICAL
            else settings.mode,
            "llm_enabled": enabled,
            "llm_model": model,
            "llm_base_url": url,
            "llm_api_key": SecretStr(key),
        }
    )


def edge_paths() -> tuple[Path, Path]:
    config = ROOT / "runtime" / "edge0.local.json"
    if config.is_file():
        raw = json.loads(config.read_text("utf-8-sig"))
        return Path(raw["executable"]), Path(raw["model"])
    return ROOT / "runtime/edge0/edge0-infer.exe", ROOT / "models/edge0_35b_assets"


def edge_installed() -> bool:
    try:
        exe, model = edge_paths()
        return bool(
            exe.is_absolute()
            and model.is_absolute()
            and exe.is_file()
            and exe.name.casefold() in ("edge0-infer.exe", "edge0-infer")
            and all(
                (model / item).is_file()
                for item in ("model.json", "base.gguf", "lora.gguf", "prerouter.gguf")
            )
        )
    except (ValueError, OSError, KeyError, TypeError):
        return False


class ModelManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.edge: subprocess.Popen[bytes] | None = None
        self.install: subprocess.Popen[bytes] | None = None

    def close(self) -> None:
        if self.edge and self.edge.poll() is None:
            self.edge.terminate()
            try:
                self.edge.wait(timeout=6)
            except subprocess.TimeoutExpired:
                self.edge.kill()
                self.edge.wait()

    def start_edge(self) -> None:
        if not edge_installed():
            raise HTTPException(409, "未找到 Edge0 引擎或权重，请先运行 Configure-Edge0.cmd。")
        with self.lock:
            if self.edge and self.edge.poll() is None:
                return
            exe, model = edge_paths()
            with httpx.Client(trust_env=False, timeout=httpx.Timeout(2, connect=0.35)) as client:
                try:
                    response = client.get(EDGE_URL + "/models")
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    pass
                else:
                    if response.is_success and any(
                        m.get("id") == "edge0" for m in response.json()["data"]
                    ):
                        return
                    raise HTTPException(409, "端口 18780 被其他服务占用。")
            self.edge = subprocess.Popen(
                [
                    str(exe),
                    "serve",
                    "--model",
                    str(model),
                    "--alias",
                    "edge0",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "18780",
                    "--device",
                    "cpu",
                    "--context",
                    "4096",
                    "--max-tokens",
                    "384",
                    "--thinking",
                    "off",
                    "--no-warmup",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=HIDDEN,
            )

    def install_bge(self) -> None:
        with self.lock:
            if self.install and self.install.poll() is None:
                return
            if not shutil.which("uv") or not (ROOT / "scripts/prepare_semantic.py").is_file():
                raise HTTPException(409, "请从项目根目录使用 Start-SecKnow.cmd 启动。")
            logs = ROOT / "logs"
            logs.mkdir(exist_ok=True)
            with (logs / "semantic-setup.log").open("wb") as log:
                self.install = subprocess.Popen(
                    [sys.executable, str(ROOT / "scripts/prepare_semantic.py")],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=HIDDEN,
                )


@router.get("")
def status(request: Request, settings: SettingsDependency) -> dict[str, Any]:
    manager: ModelManager = request.app.state.models
    process = manager.install
    code = process.poll() if process else None
    return {
        "edge_installed": edge_installed(),
        "bge_ready": package_available("FlagEmbedding")
        and model_directory_ready(settings.bge_model_path),
        "install": (
            "idle"
            if not process
            else "running"
            if code is None
            else "done"
            if code == 0
            else "failed"
        ),
    }


@router.post("/semantic")
def install_semantic(request: Request, settings: SettingsDependency) -> dict[str, Any]:
    if settings.bge_model_path != ROOT / "models/bge-m3":
        raise HTTPException(409, "模型目录已自定义，请使用本地导入脚本。")
    request.app.state.models.install_bge()
    return status(request, settings)


@router.post("/edge")
def launch_edge(request: Request) -> dict[str, str]:
    manager: ModelManager = request.app.state.models
    try:
        manager.start_edge()
        with httpx.Client(trust_env=False, timeout=httpx.Timeout(2, connect=0.35)) as client:
            for _ in range(40):
                if manager.edge and manager.edge.poll() is not None:
                    break
                try:
                    response = client.get(EDGE_URL + "/models")
                    if response.is_success and any(
                        item.get("id") == "edge0" for item in response.json()["data"]
                    ):
                        return {"base_url": EDGE_URL, "model": "edge0"}
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    pass
                time.sleep(0.25)
    except (OSError, httpx.HTTPError, ValueError, KeyError, TypeError):
        pass
    raise HTTPException(502, "Edge0 启动失败，请检查模型目录和端口 18780。")


@router.post("/test")
def test_model(
    draft: LlmConfigRequest, settings: SettingsDependency, store: StoreDependency
) -> dict[str, bool]:
    try:
        LocalLlmClient(configured_llm(settings, store, draft)).probe()
    except (RuntimeError, ValueError, OSError, httpx.HTTPError) as error:
        raise HTTPException(502, "本机模型未能完成测试，请检查服务、地址和模型名称。") from error
    return {"ok": True}
