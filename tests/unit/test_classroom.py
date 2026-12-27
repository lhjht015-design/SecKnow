from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from secknow.api.app import create_app
from secknow.classroom import create_classroom, run
from secknow.config import RuntimeMode, Settings
from secknow.stores.notebook import PAGE_SIZE, Conflict, Decision, Draft, Notebook

CODE = "example-class"
HEADERS = {"X-SecKnow-Notes": "1"}
DRAFT = {
    "title": "午后观测日志",
    "topic": "编程与数据",
    "body": "    用 RainGauge 记录降水。\n标记 <sample> 要按原样保留。\n",
}
LOCAL = "http://127.0.0.1:8765"
API = "/api/notes"


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "notes.html").write_text("<main>Class notes</main>", encoding="utf-8")
    return Settings(
        mode=RuntimeMode.STRICT_LEXICAL,
        reranker_enabled=False,
        data_root=tmp_path / "data",
        database_path=tmp_path / "data" / "secknow.db",
        corpus_root=tmp_path / "books",
        snapshot_root=tmp_path / "snapshots",
        frontend_dist=dist,
        source_manifest=tmp_path / "sources.yaml",
        model_root=tmp_path / "models",
    )


@pytest.fixture()
def clients(settings: Settings) -> Iterator[tuple[TestClient, TestClient]]:
    with (
        TestClient(
            create_app(settings),
            base_url=LOCAL,
            client=("127.0.0.1", 50121),
            headers={**HEADERS, "Origin": LOCAL},
        ) as teacher,
        TestClient(
            create_classroom(settings, class_code=CODE),
            headers={**HEADERS, "X-Class-Code": CODE},
        ) as student,
    ):
        yield teacher, student


def test_classroom_boundary_and_catalog(clients: tuple[TestClient, TestClient]) -> None:
    teacher, student = clients
    assert teacher.get(API + "/config").json() == {"review": True, "requires_code": False}
    assert student.get(API + "/config").json() == {"review": False, "requires_code": True}
    for client in clients:
        page = client.get("/notes")
        assert page.text == "<main>Class notes</main>"
        assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert student.get("/").url.path == "/notes"
    for route in ("/api/config", "/api/openapi.json", "/api/notes/review", "/api/chunks/a"):
        assert student.get(route).status_code == 404
    for route in ("/api/search", "/api/notes/review/1", "/api/documents/upload", "/api/index"):
        assert student.post(route, json={}).status_code == 404
    assert student.get(API + "/catalog", headers={"X-Class-Code": ""}).status_code == 401
    assert (
        student.post(
            API + "/submit", json=DRAFT, headers={"X-Class-Code": "wrong-code"}
        ).status_code
        == 401
    )
    assert student.get(API + "/published", headers={"X-SecKnow-Notes": ""}).status_code == 403
    catalog = student.get(API + "/catalog").json()
    assert len(catalog["notes"]) >= 36
    assert DRAFT["topic"] in catalog["topics"]
    assert all(note["body"] and note["url"] for note in catalog["notes"])


def test_only_local_workstation_reviews(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app, base_url=LOCAL, headers=HEADERS) as remote:
        assert not remote.get(API + "/config").json()["review"]
        assert remote.get(API + "/review").status_code == 403
        assert remote.post(API + "/submit", json=DRAFT).status_code == 403
    with TestClient(app, base_url=LOCAL, headers=HEADERS, client=("127.0.0.1", 50123)) as local:
        for headers in ({"Host": "other.example"}, {"Origin": "https://other.example"}):
            assert local.get(API + "/review", headers=headers).status_code == 403
            assert (
                local.post(
                    API + "/review/1",
                    headers=headers,
                    json={
                        "action": "publish",
                        "revision": 1,
                    },
                ).status_code
                == 403
            )


def test_publication_search_withdrawal_and_revision(
    clients: tuple[TestClient, TestClient],
    settings: Settings,
) -> None:
    teacher, student = clients
    query = {"query": "RainGauge"}
    submitted = student.post(API + "/submit", json=DRAFT)
    assert submitted.status_code == 201
    assert "no-store" in submitted.headers["cache-control"]
    token = submitted.json()
    assert len(token["receipt"]) == 32
    assert student.post(API + "/status", json={"receipt": "x" * 32}).status_code == 404
    pending = student.post(API + "/status", json=token).json()
    assert pending["status"] == "pending"
    assert pending["author"] == "匿名同学"
    assert pending["body"] == DRAFT["body"]
    queue = teacher.get(API + "/review").json()
    assert queue["items"] == [pending]
    assert "receipt" not in pending and "receipt_hash" not in pending
    assert not student.get(API + "/published").json()["items"]
    assert not teacher.post("/api/search", json=query).json()["hits"]
    assert not list(settings.corpus_root.rglob("*.md"))
    assert (
        student.post(
            API + "/submit",
            json={
                **DRAFT,
                "title": "另一标题",
                "body": DRAFT["body"].replace(" ", "   "),
            },
        ).status_code
        == 409
    )
    route = API + f"/review/{pending['id']}"
    approval = {"action": "publish", "revision": pending["revision"]}
    assert teacher.post(route, json=approval).status_code == 200
    assert teacher.post(route, json=approval).status_code == 409
    for term in ("午后", "rainGAUGE", "降水", "编程与数据", "匿名同学", "午后  降水", "匿名 降水"):
        page = student.get(API + "/published", params={"q": term}).json()
        assert page["total"] == 1
        assert "feedback" not in page["items"][0]
        assert "receipt_hash" not in page["items"][0]
    public = student.post(API + "/status", json=token).json()
    assert public["status"] == "published"
    first = teacher.post("/api/search", json=query).json()["hits"][0]
    assert "class_notes" in first["channels"]
    assert first["chunk"]["citation"]["title"] == DRAFT["title"]
    chunk = "/api/chunks/" + first["chunk"]["chunk_id"]
    assert teacher.get(chunk).json()["text"] == DRAFT["body"]
    updated = {**DRAFT, **token, "body": "梅雨季如何记录温度变化"}
    assert student.post(API + "/submit", json=updated).status_code == 409
    withdraw = {"action": "withdraw", "feedback": "请补充单位", "revision": public["revision"]}
    assert teacher.post(route, json=withdraw).status_code == 200
    assert not teacher.post("/api/search", json=query).json()["hits"]
    assert teacher.get(chunk).status_code == 404
    assert not student.get(API + "/published").json()["items"]
    returned = student.post(API + "/status", json=token).json()
    assert returned["status"] == "returned" and returned["feedback"] == "请补充单位"
    assert student.post(API + "/submit", json=updated).json() == token
    revised = teacher.get(API + "/review").json()["items"][0]
    assert revised["feedback"] == ""
    assert teacher.post(route, json=approval).status_code == 409
    assert teacher.post(route, json={**approval, "revision": revised["revision"]}).is_success
    assert not teacher.post("/api/search", json=query).json()["hits"]
    assert teacher.get(chunk).status_code == 404
    assert teacher.post("/api/search", json={"query": "梅雨季"}).json()["hits"]


def test_validation_and_review_feedback(clients: tuple[TestClient, TestClient]) -> None:
    teacher, student = clients
    route = API + "/submit"
    assert student.post(route, content=b"a" * 131073).status_code == 413
    assert student.post(route, content=b"abc").status_code == 415
    for changes in (
        {"topic": "不存在"},
        {"body": "  "},
        {"body": "a\x00b"},
        {"body": "x" * 20001},
        {"body": "重复行\n" * 90},
        {"title": "标题\n副标题"},
        {"status": "published"},
    ):
        assert student.post(route, json={**DRAFT, **changes}).status_code == 422
    receipt = student.post(route, json=DRAFT).json()
    feedback = {"action": "return", "revision": 1}
    assert teacher.post(API + "/review/1", json=feedback).status_code == 409
    assert teacher.post(API + "/review/1", json={**feedback, "feedback": "加上日期"}).is_success
    assert student.post(API + "/status", json=receipt).json()["feedback"] == "加上日期"
    assert not teacher.get(API + "/review").json()["items"]


def test_concurrent_duplicate_and_pagination(settings: Settings) -> None:
    notebook = Notebook(settings.data_root)
    notebook.initialize()

    def attempt(_: int) -> int:
        try:
            notebook.submit(Draft.model_validate(DRAFT))
            return 1
        except Conflict:
            return 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(attempt, range(4))) == 1
    for i in range(PAGE_SIZE):
        notebook.submit(Draft.model_validate({**DRAFT, "body": f"第 {i} 天的记录"}))
    for i in range(1, PAGE_SIZE + 2):
        notebook.decide(i, Decision(action="publish", revision=1))
    first = notebook.page("published", 0)
    second = notebook.page("published", PAGE_SIZE)
    assert first["total"] == second["total"] == PAGE_SIZE + 1
    assert len(first["items"]) == PAGE_SIZE and len(second["items"]) == 1
    assert second["items"][0]["id"] not in [item["id"] for item in first["items"]]


def test_lan_is_opt_in_and_generates_a_code(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("SECKNOW_CLASS_CODE", raising=False)
    with (
        patch("secknow.classroom.get_settings", return_value=settings),
        patch(
            "secknow.classroom.socket.gethostbyname_ex",
            return_value=("example", [], ["127.0.0.1", "192.168.1.8"]),
        ),
        patch("secknow.classroom.uvicorn.run") as serve,
    ):
        monkeypatch.setattr("sys.argv", ["classroom"])
        run()
        assert serve.call_args.kwargs["host"] == "127.0.0.1"
        assert not serve.call_args.args[0].state.class_code
        monkeypatch.setattr("sys.argv", ["classroom", "--lan"])
        run()
        assert serve.call_args.kwargs["host"] == "0.0.0.0"
        code = serve.call_args.args[0].state.class_code
        assert len(code) >= 8
        output = capsys.readouterr().out
        assert "http://192.168.1.8:8766/notes" in output and code in output
