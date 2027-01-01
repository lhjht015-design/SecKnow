from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from secknow.answer.llm import LocalLlmClient
from secknow.api.app import create_app
from secknow.config import RuntimeMode, Settings
from secknow.ingestion.pipeline import IngestionPipeline
from secknow.retrieval.library import search_library
from secknow.retrieval.questions import focus
from secknow.retrieval.service import RetrievalService

BASE = "http://127.0.0.1:8765"
CONFIG = {"model": "edge0", "enabled": True, "base_url": "http://127.0.0.1:18780/v1"}


@pytest.fixture
def local(tmp_path: Path) -> Settings:
    (tmp_path / "book").mkdir()
    return Settings(
        mode=RuntimeMode.STRICT_LEXICAL,
        embedded_worker=True,
        llm_enabled=False,
        data_root=tmp_path / "data",
        database_path=tmp_path / "data/db",
        corpus_root=tmp_path / "book",
        frontend_dist=tmp_path / "dist",
        snapshot_root=tmp_path / "snapshots",
        bge_model_path=tmp_path / "missing",
        reranker_enabled=False,
        source_manifest=tmp_path / "sources.yaml",
    )


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("虚拟地址为 24 位，页面大小为 4 KB，最多多少个页表项？", "4,096"),
        (
            "A paging system uses a 30-bit logical address and a page size of 8192 bytes. "
            "How many entries in the page table?",
            "131,072",
        ),
        ("求一个 12 位无符号整数的取值范围", "4,095"),
        ("未压缩图像分辨率为640×480像素，每个像素为24位色。计算字节数。", "921,600"),
    ],
)
def test_general_calculations(question: str, answer: str) -> None:
    plan = focus(question)
    assert plan and answer in plan.calculation


def test_topic_aliases_separate_data_structure_from_distractors() -> None:
    plan = focus("如何判断两棵二叉查找树相同？A.广度优先 B.深度优先")
    assert plan and "二叉排序树" in plan.anchors and "广度优先" not in plan.terms
    assert not plan.calculation


def test_topic_selection_respects_multiple_clues_and_exclusions() -> None:
    plan = focus("Compare priority queues and hash tables. Ignore binary trees.")
    assert plan and set(plan.topics) == {"优先队列", "哈希表"}
    assert "binary" not in plan.terms


@pytest.mark.parametrize(
    "question",
    [
        "32位逻辑地址，二级页表的页面大小为4096字节，页表项数？",
        "32位逻辑地址，分页管理，页大小为3 KB，页表项数？",
        "128位逻辑地址，分页管理，页大小为2 KB，页表项数？",
        "比较 8 位和 16 位无符号整数的最大值。",
        "未压缩的图像 101×100 像素 24 位色，计算按行对齐的容量。",
    ],
)
def test_ambiguous_or_out_of_scope_calculations_abstain(question: str) -> None:
    plan = focus(question)
    assert not plan or not plan.calculation


def test_cross_language_recall_and_no_option_drift(local: Settings) -> None:
    (local.corpus_root / "memory.txt").write_text(
        "分页管理使用页表记录对应关系，页号和页内偏移构成逻辑地址。", encoding="utf8"
    )
    (local.corpus_root / "net.txt").write_text("HTTP 缓存 ETag 协商缓存", encoding="utf8")
    IngestionPipeline(local).ingest_all()
    q = (
        "Compute the page offset in a demand paging system. The page size is 1024 bytes "
        "and the logical address is 16 bits.\n(A) ETag HTTP 缓存\n(B) SQL 幻读"
    )
    result = search_library(RetrievalService(local), q, 1)
    assert result.hits[0].chunk.citation.title == "memory"
    assert "concept" in result.hits[0].channels
    assert result.query == q
    plan = focus(q)
    assert plan and "etag" not in plan.terms and len(plan.topics) == 1


def test_two_hop_links_have_a_real_intermediate_node(local: Settings) -> None:
    path = local.corpus_root / "scope.md"
    path.write_text(
        "# 页表\n\n逻辑地址拆分成页号。\n\n"
        + "进程访问的页表映射。" * 22
        + "\n\n"
        + "页内偏移由页大小确定。" * 22,
        encoding="utf8",
    )
    local.chunk_size = 128
    local.chunk_overlap = 8
    IngestionPipeline(local).ingest_all()
    service = RetrievalService(local)
    result = search_library(service, "分页系统中逻辑地址与页内偏移和页大小有什么关系？")
    supported = [h for h in result.hits if "graph_support" in h.channels]
    assert supported
    graph = service._load_graph()
    assert graph
    for hit in supported:
        a, b, c = hit.graph_paths[0]
        assert c == hit.chunk.chunk_id and a != c
        assert graph.graph.has_edge(a, b) and graph.graph.has_edge(b, c)


def test_unfamiliar_topic_uses_rare_terms_late_in_a_long_stem(local: Settings) -> None:
    (local.corpus_root / "notes.md").write_text(
        "# 抽样方法\n\nReservoirSampling 可从未知长度的数据流中抽取样本。", encoding="utf8"
    )
    (local.corpus_root / "other.txt").write_text("HTTP 缓存 ETag", encoding="utf8")
    IngestionPipeline(local).ingest_all()
    query = (
        "Consider a university laboratory collecting measurements continuously throughout "
        "different locations and circumstances. Explain precisely which statistical procedure "
        "the researchers could implement with ReservoirSampling?A.304 HTTP ETag B.缓存"
    )
    with TestClient(create_app(local)) as c:
        data = c.post("/api/search", json={"query": query}).json()
        assert not data["reasoning"]["topics"]
        assert data["reasoning"]["terms"][0] == "reservoirsampling"
        assert data["hits"][0]["chunk"]["citation"]["title"] == "notes"


def test_setup_only_accepts_workstation_and_explicit_posts(local: Settings) -> None:
    with TestClient(create_app(local)) as c:
        assert c.get("/api/setup").status_code == 403
        assert c.put("/api/llm/config", json=CONFIG).status_code == 403
    with TestClient(create_app(local), base_url=BASE, client=("127.0.0.1", 4200)) as c:
        assert c.post("/api/setup/edge").status_code == 403
        assert (
            c.post(
                "/api/setup/semantic",
                headers={"X-SecKnow-Setup": "1", "Origin": "http://outside.example"},
            ).status_code
            == 403
        )
        assert (
            c.put(
                "/api/llm/config", json={**CONFIG, "base_url": "https://example.org/v1"}
            ).status_code
            == 400
        )
        assert not c.put("/api/llm/config", json=CONFIG).json()["active"]


def test_saved_config_takes_effect_and_errors_keep_evidence(local: Settings) -> None:
    (local.corpus_root / "lesson.txt").write_text("LakeCounter 每周记录一次气温。", encoding="utf8")
    IngestionPipeline(local).ingest_all()
    local.mode = RuntimeMode.COMPETITION
    with TestClient(create_app(local), base_url=BASE, client=("127.0.0.1", 4200)) as c:
        config = c.put("/api/llm/config", json={**CONFIG, "api_key": "test-secret"})
        assert config.json()["active"] and "test-secret" not in config.text
    with TestClient(create_app(local), base_url=BASE, client=("127.0.0.1", 4200)) as c:
        with patch.object(
            LocalLlmClient, "generate", autospec=True, return_value="每周 [E1]"
        ) as generate:
            assert c.post("/api/search", json={"query": "LakeCounter"}).is_success
            generate.assert_not_called()
            data = c.post("/api/search", json={"query": "LakeCounter", "use_llm": True}).json()
            assert data["generated_answer"] == "每周 [E1]"
            used = generate.call_args.args[0].settings
            assert used.llm_model == "edge0" and used.llm_base_url == CONFIG["base_url"]
            generate.side_effect = httpx.ConnectError("offline")
            data = c.post("/api/search", json={"query": "LakeCounter", "use_llm": True}).json()
            assert data["hits"] and not data["generated_answer"] and data["warnings"]
        c.put("/api/llm/config", json={**CONFIG, "base_url": "http://localhost:18782/v1"})
        assert not c.get("/api/llm/config").json()["api_key_configured"]


def test_plain_exports_are_indexed_without_execution(local: Settings) -> None:
    with TestClient(create_app(local)) as client:
        files = [
            ("files", (f"sample.{suffix}", f"review{suffix} local sample".encode()))
            for suffix in ("json", "csv", "log", "ts", "sql", "rst", "yaml")
        ]
        job_id = client.post("/api/documents/upload", files=files).json()["job_id"]
        for _ in range(120):
            item = client.get("/api/jobs/" + job_id).json()
            if item["status"] == "succeeded":
                break
            time.sleep(0.1)
        assert len(client.get("/api/documents").json()) == len(files)
        assert client.post("/api/search", json={"query": "reviewcsv"}).json()["hits"]
