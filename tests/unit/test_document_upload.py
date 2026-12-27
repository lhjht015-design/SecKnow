from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any
from unittest.mock import PropertyMock, patch

import fitz
import numpy as np
from docx import Document
from fastapi.testclient import TestClient

from secknow.api.app import create_app
from secknow.config import RuntimeMode, Settings
from secknow.models.bge import BgeM3Encoder
from secknow.stores.dense import LocalDenseStore
from secknow.stores.metadata import MetadataStore


def _settings(root: Path) -> Settings:
    return Settings(
        mode=RuntimeMode.STRICT_LEXICAL,
        embedded_worker=True,
        reranker_enabled=False,
        ocr_backend="none",
        database_path=root / "data" / "index.db",
        data_root=root / "data",
        corpus_root=root / "book",
        snapshot_root=root / "data" / "snapshots",
        frontend_dist=root / "dist",
        source_manifest=root / "manifest.yaml",
        bge_model_path=root / "model",
    )


def _finished(client: TestClient, job_id: str) -> dict[str, Any]:
    until = time.monotonic() + 40
    while time.monotonic() < until:
        job: dict[str, Any] = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.1)
    raise AssertionError(f"Unfinished job {job_id}")


def _documents() -> dict[str, tuple[str, bytes]]:
    word = Document()
    word.add_heading("年度观察", level=1)
    word.add_paragraph("今年三月的物候观测记录。")
    word.add_table(1, 2).cell(0, 0).text = "CedarIndex"
    stream = io.BytesIO()
    word.save(stream)
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((62, 80), "DawnLog records the temperature of a city garden in April.")
        page.insert_text((62, 110), "Morning observations help us understand seasonal changes.")
        pdf_data = pdf.tobytes()
    return {
        "DawnLog": ("清晨记录.PDF", pdf_data),
        "CedarIndex": ("树木观察.docx", stream.getvalue()),
        "LeafBook": (
            "观察 WP.md",
            "# 试验手记\n\nLeafBook 记录叶片。\n\n~~~python\nif ok:\n    print(1)\n~~~".encode(),
        ),
        "MeadowMap": ("平原地图.markdown", "## 草地\n\nMeadowMap 按高度分层。".encode()),
        "FogRecord": ("记录.py", b'raise RuntimeError("do not execute")\n# FogRecord\n'),
        "SnowLine": ("雪线.txt", "SnowLine 雪线的高度与气候相关。".encode("utf-16")),
        "SkyChart": ("星空.text", "SkyChart 春季星空图。".encode("utf-8-sig")),
    }


def test_upload_to_live_search_without_separate_worker(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    files = _documents()
    with TestClient(create_app(settings)) as client:
        assert not client.post("/api/search", json={"query": "LeafBook"}).json()["hits"]
        response = client.post(
            "/api/documents/upload", files=[("files", item) for item in files.values()]
        )
        assert response.status_code == 201
        job = _finished(client, response.json()["job_id"])
        assert job["status"] == "succeeded" and not job["error"], job
        assert len(client.get("/api/documents").json()) == len(files)
        for term, (name, _) in files.items():
            hits = client.post("/api/search", json={"query": term}).json()["hits"]
            assert hits, name
            chunk = hits[0]["chunk"]
            assert term in chunk["text"], name
            assert chunk["citation"]["title"] == Path(name).stem
            if term == "DawnLog":
                assert chunk["citation"]["page_start"] == 1
            if term == "LeafBook":
                assert "试验手记" in chunk["section_path"]
        chunks = MetadataStore(settings.database_path).active_chunks()
        assert any("    print(1)" in item.text for item in chunks)
        duplicate = client.post(
            "/api/documents/upload",
            files=[
                ("files", ("新名字.txt", files["SkyChart"][1])),
                ("files", ("另一份.markdown", files["LeafBook"][1])),
            ],
        ).json()
        assert duplicate["status"] == "indexed" and duplicate["job_id"] is None
        assert duplicate["duplicates"] == 2
        assert len(list((settings.corpus_root / "uploads").iterdir())) == len(files)
        batch = client.post(
            "/api/documents/upload",
            files=[
                ("files", files["SnowLine"]),
                ("files", ("新笔记.txt", b"HarborLog")),
            ],
        ).json()
        assert batch["duplicates"] == 1
        job = _finished(client, batch["job_id"])
        assert len(job["payload"]["paths"]) == 1
        assert job["status"] == "succeeded"
        assert client.post("/api/search", json={"query": "HarborLog"}).json()["hits"]


def test_resume_queue_and_respect_store_only(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.embedded_worker = False
    with TestClient(create_app(settings)) as client:
        saved = client.post(
            "/api/documents/upload",
            files={"files": ("note.txt", b"RainNotes")},
            data={"auto_index": "false"},
        ).json()
        assert saved["status"] == "stored" and saved["job_id"] is None
        queued = client.post(
            "/api/documents/upload", files={"files": ("review.text", b"RainNotes")}
        ).json()
        assert saved["files"][0]["relative_path"] == queued["files"][0]["relative_path"]
        assert not client.get("/api/documents").json()
    settings.embedded_worker = True
    with TestClient(create_app(settings)) as client:
        assert _finished(client, queued["job_id"])["status"] == "succeeded"
        assert client.post("/api/search", json={"query": "RainNotes"}).json()["hits"]


def test_indexed_uploads_publish_matching_local_vectors(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.mode = RuntimeMode.COMPETITION
    store = MetadataStore(settings.database_path)
    dense = LocalDenseStore(
        settings.data_root / "dense", lambda: store.get_setting("active_tfidf_version")
    )

    def encode(texts: list[str]) -> tuple[np.ndarray, list[dict[int, float]]]:
        vectors = [[1, 0] if "seaside" in text else [0, 1] for text in texts]
        return np.asarray(vectors, dtype=np.float32), [{} for _ in texts]

    with (
        patch.object(BgeM3Encoder, "available", new_callable=PropertyMock, return_value=True),
        patch.object(BgeM3Encoder, "encode", side_effect=encode),
        patch("secknow.ingestion.pipeline.MilvusStore.healthy", return_value=False),
        patch("secknow.ingestion.pipeline.Neo4jStore") as graph,
        TestClient(create_app(settings)) as client,
    ):
        graph.return_value.healthy.return_value = False
        for name in ("seaside", "desert"):
            upload = client.post(
                "/api/documents/upload", files={"files": (name + ".txt", name.encode())}
            ).json()
            assert _finished(client, upload["job_id"])["status"] == "succeeded"
            hits = dense.search([1, 0])
            assert {hit.chunk_id for hit in hits} == {row.chunk_id for row in store.active_chunks()}
            assert store.get_chunks([hits[0].chunk_id])[hits[0].chunk_id].text == "seaside"
