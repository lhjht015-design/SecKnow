"""Serve only the class notebook. The private workstation stays on its own port."""

from __future__ import annotations

import argparse
import os
import secrets
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from ipaddress import IPv4Address

import uvicorn
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from secknow.api.notes import mount_notes
from secknow.config import Settings, get_settings


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.notebook.initialize()
    yield


def create_classroom(settings: Settings, *, class_code: str = "") -> FastAPI:
    app = FastAPI(
        title="SecKnow 班级笔记",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=_lifespan,
    )
    app.state.settings = settings
    mount_notes(app, local_review=False, class_code=class_code)
    assets = settings.frontend_dist / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/")
    def home() -> RedirectResponse:
        return RedirectResponse("/notes")

    return app


def _local_addresses() -> list[str]:
    """Suggest shareable links from this computer's own private IPv4 addresses."""
    try:
        addresses = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        return []
    return sorted(
        {
            str(ip)
            for ip in map(IPv4Address, addresses)
            if ip.is_private and not (ip.is_loopback or ip.is_link_local or ip.is_unspecified)
        }
    )


def run() -> None:
    parser = argparse.ArgumentParser(description="SecKnow 班级笔记")
    parser.add_argument("--lan", action="store_true", help="允许局域网内的同学访问投稿页")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    settings = get_settings()
    if not 1024 <= args.port <= 65535 or args.port == settings.port:
        parser.error("请选择 1024 至 65535 之间且与工作台不同的端口。")
    if not (settings.frontend_dist / "notes.html").is_file():
        parser.error("请先在项目根目录执行 npm --prefix frontend run build")
    code = os.environ.get("SECKNOW_CLASS_CODE", "").strip()
    if args.lan and not code:
        code = secrets.token_urlsafe(9)
    if code and (not code.isascii() or not code.isprintable() or not 8 <= len(code) <= 128):
        parser.error("班级码应为 8 至 128 个可打印的 ASCII 字符。")
    if code:
        print(f"本次班级码  {code}", flush=True)
    print(f"本机预览  http://127.0.0.1:{args.port}/notes", flush=True)
    if args.lan:
        print("仅在可信局域网内使用。请选用与同学连接同一网络的地址。", flush=True)
        for address in _local_addresses() or ["<本机局域网地址>"]:
            print(f"同学访问  http://{address}:{args.port}/notes", flush=True)
    print(f"本机审核  http://127.0.0.1:{settings.port}/notes  （请另外启动工作台）", flush=True)
    uvicorn.run(
        create_classroom(settings, class_code=code),
        host="0.0.0.0" if args.lan else "127.0.0.1",
        port=args.port,
        proxy_headers=False,
        access_log=False,
        limit_concurrency=64,
    )


if __name__ == "__main__":
    run()
