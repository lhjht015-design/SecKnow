from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from secknow.config import RuntimeMode, Settings
from secknow.graph.builder import KnowledgeGraph
from secknow.indexing.tfidf import TfidfIndex
from secknow.ingestion.pipeline import IngestionPipeline
from secknow.stores.metadata import (
    IndexBase,
    IndexChangedError,
    JobLeaseLostError,
    _cached_segment,
    segment_for_fts,
)
from secknow.worker import Worker


@pytest.fixture
def pipeline(tmp_path: Path) -> IngestionPipeline:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    return IngestionPipeline(
        Settings(
            mode=RuntimeMode.STRICT_LEXICAL,
            corpus_root=corpus,
            data_root=tmp_path / "data",
            database_path=tmp_path / "data" / "store.db",
            source_manifest=tmp_path / "sources.yaml",
            bge_model_path=tmp_path / "model",
        )
    )


def assert_snapshot(pipeline: IngestionPipeline, count: int) -> None:
    store = pipeline.store
    data = pipeline.settings.data_root
    tfidf = TfidfIndex.load(data / "tfidf" / store.get_setting("active_tfidf_version"))
    graph_path = data / "graph" / f"{store.get_setting('active_graph_version')}.json.gz"
    graph = KnowledgeGraph.load(graph_path).graph
    ids = {chunk.chunk_id for chunk in store.active_chunks()}
    assert len(ids) == len(tfidf.chunk_ids) == count
    assert ids == set(tfidf.chunk_ids)
    assert ids == {node for node, kind in graph.nodes(data="kind") if kind == "chunk"}


def test_one_build_per_import_and_no_duplicate_fts_rows(pipeline: IngestionPipeline) -> None:
    assert pipeline.ingest_all() == ()
    corpus = pipeline.settings.corpus_root
    (corpus / "b.txt").write_text("Library catalog", encoding="utf-8")
    (corpus / "a.txt").write_text("Library hours", encoding="utf-8")
    (corpus / "bad.pdf").write_bytes(b"invalid signature")
    with (
        patch.object(TfidfIndex, "fit", autospec=True, side_effect=TfidfIndex.fit) as fit,
        patch.object(
            KnowledgeGraph, "build", autospec=True, side_effect=KnowledgeGraph.build
        ) as build,
    ):
        first, second = pipeline.ingest_all()
        assert fit.call_count == build.call_count == 1
    assert [first.document.title, second.document.title] == ["a", "b"]
    assert first.tfidf_version == second.tfidf_version
    assert first.graph_version == second.graph_version
    pipeline.ingest_all()
    assert len(pipeline.store.search_fts("library")) == 2
    (corpus / "a.txt").write_text("Library calendar", encoding="utf-8")
    pipeline.ingest_all()
    assert len(pipeline.store.search_fts("library")) == 2
    assert not pipeline.store.search_fts("hours")
    assert pipeline.store.search_fts("calendar")
    assert_snapshot(pipeline, 2)


def test_failed_reimport_keeps_active_document(pipeline: IngestionPipeline) -> None:
    source = pipeline.settings.corpus_root / "notes.py"
    source.write_text("def calendar():\n    return 42\n", encoding="utf-8")
    original = pipeline.ingest_path(source)
    with (
        patch.object(TfidfIndex, "fit", side_effect=RuntimeError("interrupted")),
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        pipeline.ingest_path(source)
    assert pipeline.store.active_code_symbols() == original.symbols
    assert pipeline.store.active_chunks() == original.chunks
    assert pipeline.store.search_fts("calendar")
    assert_snapshot(pipeline, 1)


def test_sqlite_failure_rolls_back_whole_batch(pipeline: IngestionPipeline) -> None:
    corpus = pipeline.settings.corpus_root
    source = corpus / "a.txt"
    source.write_text("original", encoding="utf-8")
    original = pipeline.ingest_path(source)
    source.write_text("updated", encoding="utf-8")
    (corpus / "b.txt").write_text("additional", encoding="utf-8")
    store = pipeline.store
    with store.transaction() as db:
        db.execute("""
            CREATE TRIGGER abort_publish BEFORE UPDATE ON settings
            WHEN NEW.key='active_graph_version'
            BEGIN SELECT RAISE(ABORT, 'test rollback'); END
        """)
    with pytest.raises(sqlite3.IntegrityError, match="test rollback"):
        pipeline.ingest_all()
    assert len(store.list_documents(active_only=False)) == 1
    assert store.active_chunks() == original.chunks
    assert store.search_fts("original")
    assert not store.search_fts("updated additional")
    assert_snapshot(pipeline, 1)


def test_concurrent_publication_rebuilds_with_other_writer(
    pipeline: IngestionPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = pipeline.settings.corpus_root
    (corpus / "a.txt").write_text("first", encoding="utf-8")
    (corpus / "b.txt").write_text("second", encoding="utf-8")
    other = IngestionPipeline(pipeline.settings)
    original = pipeline.store.index_base
    calls = 0

    def interleave(sources: list[str]) -> IndexBase:
        nonlocal calls
        base = original(sources)
        calls += 1
        if calls == 1:
            other.ingest_path(corpus / "b.txt")
        return base

    monkeypatch.setattr(pipeline.store, "index_base", interleave)
    pipeline.ingest_path(corpus / "a.txt")
    assert calls == 2
    assert_snapshot(pipeline, 2)


def test_same_file_edit_is_not_overwritten_on_retry(pipeline: IngestionPipeline) -> None:
    source = pipeline.settings.corpus_root / "guide.txt"
    source.write_text("outdated", encoding="utf-8")
    other = IngestionPipeline(pipeline.settings)
    original = pipeline.store.index_base

    def edit(sources: list[str]) -> IndexBase:
        base = original(sources)
        source.write_text("latest", encoding="utf-8")
        other.ingest_path(source)
        return base

    with (
        patch.object(pipeline.store, "index_base", side_effect=edit),
        pytest.raises(IndexChangedError, match="Document changed"),
    ):
        pipeline.ingest_path(source)
    assert pipeline.store.search_fts("latest")
    assert not pipeline.store.search_fts("outdated")
    assert_snapshot(pipeline, 1)


def test_segmentation_leaves_writer_available_for_heartbeat(pipeline: IngestionPipeline) -> None:
    source = pipeline.settings.corpus_root / "guide.txt"
    source.write_text("library", encoding="utf-8")
    store = pipeline.store
    store.create_job("job", "ingest", {"path": "."})
    store.lease_job("worker")
    batch = [pipeline.prepare_path(source)]

    def segment(text: str) -> str:
        with closing(store.connect()) as db:
            db.execute("PRAGMA busy_timeout=0")
            db.execute("UPDATE jobs SET progress=0.5 WHERE job_id='job'")
        return segment_for_fts(text)

    with patch("secknow.stores.metadata.segment_for_fts", side_effect=segment):
        pipeline.publish(batch, job_lease=("job", "worker"))
    job = store.get_job("job")
    assert job and job["progress"] == 0.5
    assert_snapshot(pipeline, 1)


def test_lost_job_cannot_publish(pipeline: IngestionPipeline) -> None:
    source = pipeline.settings.corpus_root / "new.txt"
    source.write_text("new", encoding="utf-8")
    store = pipeline.store
    store.create_job("job", "ingest", {"path": "."})
    store.lease_job("new-owner")
    with pytest.raises(JobLeaseLostError):
        pipeline.publish([pipeline.prepare_path(source)], job_lease=("job", "old-owner"))
    assert not store.list_documents()
    assert store.get_setting("active_tfidf_version") is None


def test_worker_flushes_batches_even_if_last_file_fails(
    pipeline: IngestionPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = pipeline.settings.corpus_root
    for name in ("alpha", "beta", "gamma"):
        (corpus / f"{name}.txt").write_text(name, encoding="utf-8")
    (corpus / "z.txt").write_text("", encoding="utf-8")
    monkeypatch.setattr("secknow.worker._BATCH_DOCUMENTS", 2)
    pipeline.store.create_job("job", "ingest", {"paths": [".", "alpha.txt"]})
    worker = Worker(pipeline.settings)
    with patch.object(TfidfIndex, "fit", autospec=True, side_effect=TfidfIndex.fit) as fit:
        assert worker.run_once()
        assert fit.call_count == 2
    job = pipeline.store.get_job("job")
    assert job and job["status"] == "succeeded"
    assert job["stage"] == "completed-with-1-issues"
    assert "z.txt" in job["error"]
    assert_snapshot(pipeline, 3)


def test_optional_mirrors_only_receive_committed_changes(
    pipeline: IngestionPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = pipeline.settings.corpus_root
    (corpus / "existing.txt").write_text("existing", encoding="utf-8")
    pipeline.ingest_all()
    batch = []
    for name in ("alpha", "beta"):
        source = corpus / f"{name}.txt"
        source.write_text(name, encoding="utf-8")
        batch.append(pipeline.prepare_path(source))
    pipeline.settings.mode = RuntimeMode.COMPETITION
    encoder = Mock(available=True)
    encoder.encode.return_value = (np.eye(3, dtype=np.float32), [{i: 1.0} for i in range(3)])
    milvus = Mock()
    milvus.upsert.side_effect = [RuntimeError("offline"), None]
    monkeypatch.setattr(pipeline, "encoder", encoder)
    monkeypatch.setattr(pipeline, "milvus", milvus)
    with patch("secknow.ingestion.pipeline.Neo4jStore") as neo4j:
        with pytest.raises(JobLeaseLostError):
            pipeline.publish(batch, job_lease=("job", "stale-owner"))
        milvus.upsert.assert_not_called()
        neo4j.assert_not_called()
        first, second = pipeline.publish(batch)
        neo4j.return_value.replace_graph.assert_called_once()
    assert first.warnings and not second.warnings
    assert milvus.upsert.call_count == 2
    for index, call in enumerate(milvus.upsert.call_args_list):
        chunks, dense, sparse = call.args
        assert chunks == batch[index].chunks
        assert dense.argmax() == index + 1
        assert sparse == [{index + 1: 1.0}]
    milvus.delete_source_versions_except.assert_called_once_with(
        second.document.source_id, second.document.version_id
    )
    assert_snapshot(pipeline, 3)


def test_fts_cache_reuses_titles_without_retaining_long_bodies() -> None:
    _cached_segment.cache_clear()
    assert segment_for_fts("Library") == segment_for_fts("Library") == "library"
    assert _cached_segment.cache_info().hits == 1
    assert segment_for_fts("Archive " * 300).split() == ["archive"] * 300
    assert _cached_segment.cache_info().currsize == 1
