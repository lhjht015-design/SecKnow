from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from docx import Document
from fastapi.testclient import TestClient

from secknow.api.app import create_app
from secknow.config import RuntimeMode, Settings
from secknow.ingestion.discovery import DocumentDiscovery, UnsafeCorpusPath
from secknow.ingestion.pipeline import IngestionPipeline
from secknow.models.bge import BgeM3Encoder
from secknow.retrieval.library import search_library
from secknow.retrieval.service import RetrievalService
from secknow.stores.dense import LocalDenseStore
from secknow.stores.metadata import MetadataStore


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    root = tmp_path / "corpus"
    root.mkdir()
    return Settings(
        mode=RuntimeMode.STRICT_LEXICAL,
        reranker_enabled=False,
        database_path=tmp_path / "db.sqlite",
        corpus_root=root,
        source_manifest=tmp_path / "manifest.yml",
        data_root=tmp_path,
        snapshot_root=tmp_path / "snapshots",
        frontend_dist=tmp_path / "dist",
        bge_model_path=tmp_path / "model",
    )


@pytest.fixture
def catalog_settings(settings: Settings) -> Settings:
    rows = [
        {"title": title, "group": f"test-{i}", "aliases": aliases, "summary": f"fixture {i}",
         "example": "test", "url": "https://example.org/"}
        for i, (title, aliases) in enumerate([
            ("CORS 与预检请求", ["预检请求"]), ("进程与线程的区别", ["进程", "线程"]),
            ("HTTP 缓存与 ETag", ["ETag"]), ("TCP 的字节流与可靠传输", ["TCP"]),
        ])
    ]
    (settings.data_root / "study_notes.json").write_text(json.dumps(rows), encoding="utf-8")
    return settings


def test_empty_install_has_no_bundled_catalog(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/study").json() == {}


def test_catalog_opens_offline_and_has_resolvable_citations(catalog_settings: Settings) -> None:
    settings = catalog_settings
    with TestClient(create_app(settings)) as client:
        catalog = client.get("/api/study").json()
        titles = [title for group in catalog.values() for title in group]
        assert len(catalog) == 4
        assert len(titles) == len(set(titles)) == 4
        for title in titles:
            body = client.post("/api/search", json={"query": "笔记：" + title}).json()
            assert len(body["hits"]) == 1
            chunk = body["hits"][0]["chunk"]
            assert chunk["citation"]["title"] == title
            assert chunk["citation"]["url"].startswith("https://")
            assert body["answer"]["sections"][0]["items"][0]["citation"] == chunk["citation"]
            assert client.get("/api/chunks/" + chunk["chunk_id"]).json() == chunk


@pytest.mark.parametrize(
    ("question", "title"),
    [
        ("请问预检请求是什么？", "CORS 与预检请求"),
        ("进程和线程有什么区别？", "进程与线程的区别"),
        ("缓存里的ETag是什么", "HTTP 缓存与 ETag"),
        ("什么是 tCp？", "TCP 的字节流与可靠传输"),
    ],
)
def test_natural_question_and_english_alias(
    catalog_settings: Settings, question: str, title: str
) -> None:
    result = search_library(RetrievalService(catalog_settings), question, 1)
    assert result.query == question
    assert result.hits[0].chunk.citation.title == title


def test_book_scope_filters_before_limiting_and_ignores_ocr_spaces(settings: Settings) -> None:
    for name in ("课堂笔记", "其他教材", "其他讲义"):
        text = "中 断类型码是一个编号。" if name == "课堂笔记" else "中断类型码。"
        (settings.corpus_root / (name + ".txt")).write_text(text, encoding="utf-8")
    IngestionPipeline(settings).ingest_all()
    service = RetrievalService(settings)
    result = search_library(service, "《课堂笔记》里的中断类型码怎么理解？", 1)
    assert result.hits[0].chunk.citation.title == "课堂笔记"
    assert not search_library(service, "《不存在》TCP").hits
    assert not search_library(service, "《%》TCP").hits
    assert search_library(service, "《课堂笔记》").hits


def test_duplicate_passages_do_not_fill_results(settings: Settings) -> None:
    for i, text in enumerate(("课程选修规则。", "课程选修规则。", "课程成绩记录与统计。")):
        (settings.corpus_root / f"{i}.txt").write_text(text, encoding="utf8")
    IngestionPipeline(settings).ingest_all()
    result = search_library(RetrievalService(settings), "课程", 2)
    assert len({hit.chunk.text for hit in result.hits}) == 2
    assert [hit.rank for hit in result.hits] == [1, 2]
    assert not search_library(RetrievalService(settings), "presetting", 2).hits


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("fake.txt", b"abc\x00def"),
        ("fake.md", b"   \n  "),
        ("fake.docx", b"PK\x03\x04invalid"),
        ("broken.pdf", b"%PDF-1.7\n"),
        ("flood.md", b"same phrase same phrase\n" * 80),
    ],
)
def test_upload_rejects_invalid_batch_before_publish(
    settings: Settings, name: str, data: bytes
) -> None:
    with TestClient(create_app(settings)) as client:
        result = client.post(
            "/api/documents/upload",
            files=[("files", ("ok.md", b"hello")), ("files", (name, data))],
        )
    assert result.status_code == 415
    assert not list((settings.corpus_root / "uploads").iterdir())


def test_duplicate_upload_and_modified_file_guard(settings: Settings) -> None:
    settings.embedded_worker = False
    data = ("个人笔记\n" + "章节小结和复习题目\n" * 100 + "结论各不相同").encode("utf-16")
    doc = Document()
    doc.add_paragraph("Example")
    word = io.BytesIO()
    doc.save(word)
    with TestClient(create_app(settings)) as client:
        result = client.post(
            "/api/documents/upload",
            files=[
                ("files", ("a.txt", data)),
                ("files", ("renamed.txt", data)),
                ("files", ("guide.docx", word.getvalue())),
            ],
        ).json()
        assert len(result["files"]) == 2
        job = MetadataStore(settings.database_path).get_job(result["job_id"])
        assert job and job["status"] == "queued"
        again = client.post("/api/documents/upload", files={"files": ("copy.txt", data)}).json()
        path = again["files"][0]["relative_path"]
        assert path == result["files"][0]["relative_path"]
        assert len(list((settings.corpus_root / "uploads").iterdir())) == 2
    source = settings.corpus_root / path
    source.write_bytes(b"unexpected edit")
    with pytest.raises(UnsafeCorpusPath):
        DocumentDiscovery(settings.corpus_root).inspect(source)


def test_bad_dense_rows_are_skipped_without_rewriting_snapshot(tmp_path: Path) -> None:
    snapshot = tmp_path / "v.npz"
    np.savez(
        snapshot,
        matrix=np.array([[0, 0], [np.nan, 1], [0, np.inf], [2, 1], [2, 1], [1, 0]]),
        chunk_ids=["zero", "nan", "infinite", "same", "same", "good"],
    )
    original = snapshot.read_bytes()
    store = LocalDenseStore(tmp_path, lambda: "v")
    assert [hit.chunk_id for hit in store.search([1.0, 0.0])] == ["good"]
    assert store.search([np.nan, 0.0]) == []
    assert snapshot.read_bytes() == original


def test_embedding_cache_rejects_invalid_dimensions_and_weights(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"hidden_size": 2}', encoding="utf8")
    model = BgeM3Encoder(tmp_path, cache_dir=tmp_path / "cache", model_revision="rev")
    path = model._cache_path("text")
    path.parent.mkdir(parents=True)
    bad_rows: list[tuple[list[int], list[float]]] = [
        ([0, 0], [1]), ([1], [1]), ([1, 0], [-1]), ([1, 0], [np.nan])
    ]
    for dense, weights in bad_rows:
        np.savez(path, dense=dense, token_ids=[1], weights=weights)
        assert model._load_cached("text") is None
    path.write_bytes(b"not an npz")
    assert model._load_cached("text") is None
