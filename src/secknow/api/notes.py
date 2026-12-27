"""The class-facing router has no authority to publish or read pending submissions."""

from __future__ import annotations

import secrets
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from secknow.api.schemas import SettingsDependency
from secknow.retrieval.library import study_notes
from secknow.stores.notebook import TOPICS, Conflict, Decision, Draft, Notebook, Status


class NoteRequestLimit:
    """Require bounded JSON, and keep submissions and review responses out of caches."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith("/api/notes/"):
            await self.app(scope, receive, send)
            return

        async def private_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["cache-control"] = "private, no-store"
            await send(message)

        if scope["method"] == "POST":
            request = Request(scope, receive)
            length = request.headers.get("content-length", "")
            if not length.isdecimal() or len(length) > 6 or int(length) > 128 * 1024:
                response = JSONResponse({"detail": "请缩短笔记后重新提交。"}, status_code=413)
                await response(scope, receive, send)
                return
            if request.headers.get("content-type", "").split(";")[0] != "application/json":
                response = JSONResponse({"detail": "只接收 JSON 文本。"}, status_code=415)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, private_send)


def _local(request: Request) -> bool:
    hosts = {"127.0.0.1", "localhost", "::1"}
    return bool(
        request.app.state.local_review
        and request.client
        and request.client.host in hosts
        and request.url.hostname in hosts
        and request.headers.get("origin", str(request.base_url).rstrip("/"))
        == str(request.base_url).rstrip("/")
    )


def _authorize(request: Request) -> None:
    if request.app.state.local_review and not _local(request):
        raise HTTPException(403, "请使用独立的班级投稿地址。")
    if request.headers.get("x-secknow-notes") != "1":
        raise HTTPException(403, "请通过笔记页面访问。")
    code = request.app.state.class_code
    if code and not secrets.compare_digest(
        request.headers.get("x-class-code", "").encode(), code.encode()
    ):
        raise HTTPException(401, "班级码不正确或已更换。")


def _store(request: Request) -> Notebook:
    return cast(Notebook, request.app.state.notebook)


Store = Annotated[Notebook, Depends(_store)]
public = APIRouter(prefix="/api/notes", dependencies=[Depends(_authorize)])
review = APIRouter(prefix="/api/notes/review", dependencies=[Depends(_authorize)])


class Receipt(BaseModel):
    receipt: str = Field(pattern=r"^[A-Za-z0-9_-]{32}$")


@public.get("/catalog")
def catalog() -> dict[str, Any]:
    return {
        "topics": TOPICS,
        "notes": [
            {
                "title": note.title,
                "topic": note.group,
                "aliases": note.aliases,
                "author": "SecKnow",
                "body": note.summary + "\n\n" + note.example,
                "url": str(note.url),
            }
            for note in study_notes()
        ],
    }


@public.post("/submit", status_code=201)
def submit(payload: Draft, store: Store) -> dict[str, str]:
    try:
        return {"receipt": store.submit(payload)}
    except Conflict as error:
        raise HTTPException(409, str(error)) from error


@public.post("/status")
def progress(payload: Receipt, store: Store) -> dict[str, Any]:
    result = store.status(payload.receipt)
    if result is None:
        raise HTTPException(404, "没有找到该回执，请检查是否复制完整。")
    return result


@public.get("/published")
def published(
    store: Store, q: str = Query("", max_length=100), offset: int = Query(0, ge=0, le=10**8)
) -> dict[str, Any]:
    return store.page("published", offset, q.strip())


@review.get("")
def queue(
    store: Store,
    status: Status = "pending",
    offset: int = Query(0, ge=0, le=10**8),
) -> dict[str, Any]:
    return store.page(status, offset, review=True)


@review.post("/{note_id}")
def decide(
    note_id: Annotated[int, Path(ge=1, le=2**63 - 1)], payload: Decision, store: Store
) -> dict[str, bool]:
    try:
        store.decide(note_id, payload)
    except Conflict as error:
        raise HTTPException(409, str(error)) from error
    return {"ok": True}


def mount_notes(app: FastAPI, *, local_review: bool, class_code: str = "") -> None:
    app.state.local_review = local_review
    app.state.class_code = class_code
    app.state.notebook = Notebook(app.state.settings.data_root)
    app.add_middleware(NoteRequestLimit)
    app.include_router(public)
    if local_review:
        app.include_router(review)

    @app.get("/api/notes/config")
    def config(request: Request) -> dict[str, bool]:
        return {"review": _local(request), "requires_code": bool(class_code)}

    @app.get("/notes", include_in_schema=False)
    def page(settings: SettingsDependency) -> FileResponse:
        path = settings.frontend_dist / "notes.html"
        if not path.is_file():
            raise HTTPException(503, "请先构建前端。")
        return FileResponse(
            path,
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": (
                    "default-src 'self'; object-src 'none'; base-uri 'none'; "
                    "frame-ancestors 'none'; form-action 'self'; img-src 'self' data:"
                ),
            },
        )
