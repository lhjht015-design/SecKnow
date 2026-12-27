from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from secknow.config import Settings
from secknow.domain.models import Chunk, CodeSymbol, DocumentFormat, ParsedElement, SourceDocument
from secknow.graph.builder import KnowledgeGraph
from secknow.graph.entities import EntityExtractor
from secknow.indexing.chunker import EmbeddingFunction, SemanticChunker
from secknow.indexing.tfidf import TfidfIndex
from secknow.ingestion.code_parser import CodeParser
from secknow.ingestion.discovery import DocumentDiscovery
from secknow.ingestion.document_parser import (
    PdfExtractor,
    parse_with_unstructured,
    select_ocr_engine,
)
from secknow.ingestion.text_parser import parse_docx, parse_markdown, parse_plain
from secknow.models.bge import BgeM3Encoder
from secknow.stores.metadata import IndexChangedError, MetadataStore, PreparedDocument
from secknow.stores.milvus import MilvusStore
from secknow.stores.neo4j import Neo4jStore


@dataclass(frozen=True)
class IngestionResult:
    document: SourceDocument
    elements: tuple[ParsedElement, ...]
    symbols: tuple[CodeSymbol, ...]
    chunks: tuple[Chunk, ...]
    tfidf_version: str
    graph_version: str
    warnings: tuple[str, ...] = ()


def _quarantine_warnings(elements: Sequence[ParsedElement]) -> list[str]:
    return [
        f"page:{element.page}:"
        + "|".join(dict.fromkeys(element.diagnostics or ("quarantined",)))
        for element in elements
        if element.metadata.get("disposition") == "quarantine"
    ]


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings,
        store: MetadataStore | None = None,
        embed: EmbeddingFunction | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or MetadataStore(settings.database_path)
        self.store.initialize()
        self.discovery = DocumentDiscovery(settings.corpus_root)
        self.chunker = SemanticChunker(settings.chunk_size, settings.chunk_overlap)
        self.code_parser = CodeParser()
        self.encoder = BgeM3Encoder(
            settings.bge_model_path,
            settings.device,
            settings.embedding_batch_size,
            cache_dir=settings.data_root / "embeddings" / "bge-m3",
            model_revision=settings.bge_model_revision,
        )
        self.embed = embed
        if self.embed is None and settings.semantic_enabled and self.encoder.available:
            self.embed = self._dense_embed
        self.milvus = MilvusStore(
            settings.milvus_uri,
            settings.milvus_token.get_secret_value() if settings.milvus_token else None,
        )
        self.entity_extractor = EntityExtractor.from_yaml(
            settings.source_manifest.parent / "security_entities.yaml"
        )

    def ingest_path(self, path: Path) -> IngestionResult:
        return self.publish([self.prepare_path(path)])[0]

    def ingest_all(self) -> tuple[IngestionResult, ...]:
        return self.publish([self._prepare(doc) for doc in self.discovery.iter_documents()])

    def prepare_path(self, path: Path) -> PreparedDocument:
        return self._prepare(self.discovery.inspect(path))

    def _prepare(self, document: SourceDocument) -> PreparedDocument:
        elements = self._parse(document)
        if not elements:
            raise ValueError(f"Document produced no indexable elements: {document.relative_path}")
        symbols = self._symbols(document, elements)
        warning_list = _quarantine_warnings(elements)
        try:
            chunks = self.chunker.chunk(
                document,
                elements,
                self.embed if self.settings.semantic_enabled else None,
            )
        except (RuntimeError, FileNotFoundError, MemoryError, OSError, ValueError) as error:
            if self.embed is None:
                raise
            warning_list.append(f"语义切片降级：{type(error).__name__}")
            chunks = self.chunker.chunk(document, elements, None)
        if not chunks:
            raise ValueError(f"Document produced no chunks: {document.relative_path}")
        return PreparedDocument(document, elements, symbols, chunks, tuple(warning_list))

    def publish(
        self,
        batch: Sequence[PreparedDocument],
        *,
        job_lease: tuple[str, str] | None = None,
    ) -> tuple[IngestionResult, ...]:
        """Build one snapshot for the batch. Retry once if another writer published first."""
        if not batch:
            return ()
        sources = [item.document.source_id for item in batch]
        if len(set(sources)) != len(sources):
            raise ValueError("Duplicate document source in batch")
        try:
            return self._publish(batch, sources, job_lease)
        except IndexChangedError:
            # A retry must not overwrite a newer edit to one of these same files.
            for item in batch:
                latest = self.discovery.inspect(Path(item.document.absolute_path))
                if latest.version_id != item.document.version_id:
                    raise IndexChangedError(f"Document changed: {latest.relative_path}") from None
        return self._publish(batch, sources, job_lease)

    def _publish(
        self,
        batch: Sequence[PreparedDocument],
        sources: Sequence[str],
        job_lease: tuple[str, str] | None,
    ) -> tuple[IngestionResult, ...]:
        def report_stage(stage: str) -> None:
            if job_lease:
                self.store.update_job(job_lease[0], stage=stage, owner=job_lease[1])

        base = self.store.index_base(sources)
        candidate_chunks = (*base.chunks, *(chunk for item in batch for chunk in item.chunks))
        candidate_symbols = (*base.symbols, *(symbol for item in batch for symbol in item.symbols))
        warning_list: list[str] = []
        tfidf = TfidfIndex()
        tfidf_version = tfidf.fit(candidate_chunks)
        tfidf.save(self.settings.data_root / "tfidf")

        dense = None
        sparse = None
        if self.settings.semantic_enabled:
            if not self.encoder.available:
                warning_list.append("BGE-M3 未安装，跳过语义边与向量写入")
            else:
                report_stage("embedding")
                try:
                    dense, sparse = self.encoder.encode(
                        [chunk.text for chunk in candidate_chunks]
                    )
                except (RuntimeError, FileNotFoundError, MemoryError, OSError, ValueError) as error:
                    warning_list.append(f"BGE-M3 编码降级：{type(error).__name__}")

        report_stage("graph")
        graph = KnowledgeGraph(self.entity_extractor)
        graph.build(candidate_chunks, candidate_symbols)
        if dense is not None:
            graph.add_semantic_edges(
                [chunk.chunk_id for chunk in candidate_chunks],
                dense,
                top_k=self.settings.semantic_edge_top_k,
                threshold=self.settings.semantic_edge_threshold,
                block_size=self.settings.semantic_edge_block_size,
            )
        graph_dir = self.settings.data_root / "graph"
        graph_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=graph_dir) as staging:
            graph_path = Path(staging) / "graph.json.gz"
            graph_version = graph.save(graph_path)
            graph_path.replace(graph_dir / f"{graph_version}.json.gz")

        report_stage("publishing")
        if dense is not None:
            # LocalDenseStore follows the TF-IDF pointer. Finish the matching file
            # before that pointer can become visible to a concurrent search.
            try:
                directory = self.settings.data_root / "dense"
                directory.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=directory) as staging:
                    snapshot = Path(staging) / "dense.npz"
                    np.savez(snapshot, chunk_ids=np.asarray(tfidf.chunk_ids), matrix=dense)
                    snapshot.replace(directory / f"{tfidf_version}.npz")
            except OSError as error:
                warning_list.append(f"本地向量索引写入失败：{type(error).__name__}")

        self.store.publish_batch(
            batch,
            tfidf_version,
            graph_version,
            expected_versions=base.versions,
            job_lease=job_lease,
        )

        # External mirrors are optional. Never remove old vectors before a local commit.
        vector_warnings: dict[str, str] = {}
        if dense is not None and sparse is not None:
            if not self.milvus.healthy():
                warning_list.append("Milvus 不可用，跳过向量写入")
            else:
                start = len(base.chunks)
                for item in batch:
                    end = start + len(item.chunks)
                    issue = self._sync_vectors(item, dense[start:end], sparse[start:end])
                    if issue:
                        vector_warnings[item.document.source_id] = issue
                    start = end

        if self.settings.infrastructure_enabled:
            neo4j = Neo4jStore(
                self.settings.neo4j_uri,
                self.settings.neo4j_user,
                self.settings.neo4j_password.get_secret_value(),
            )
            try:
                if not neo4j.healthy():
                    warning_list.append("Neo4j 不可用，保留 NetworkX 图快照")
                else:
                    neo4j.replace_graph(graph.graph, graph_version)
            except Exception as error:
                warning_list.append(f"Neo4j 图同步降级：{type(error).__name__}")
            finally:
                neo4j.close()

        results: list[IngestionResult] = []
        for item in batch:
            warnings = [*item.warnings, *warning_list]
            if issue := vector_warnings.get(item.document.source_id):
                warnings.append(issue)
            results.append(
                IngestionResult(
                    item.document,
                    item.elements,
                    item.symbols,
                    item.chunks,
                    tfidf_version,
                    graph_version,
                    tuple(warnings),
                )
            )
        return tuple(results)

    def _sync_vectors(
        self,
        item: PreparedDocument,
        dense: np.ndarray,
        sparse: Sequence[dict[int, float]],
    ) -> str | None:
        try:
            self.milvus.upsert(item.chunks, dense, sparse)
        except Exception as error:
            return f"向量写入降级：{type(error).__name__}"
        try:
            self.milvus.delete_source_versions_except(
                item.document.source_id, item.document.version_id
            )
        except Exception as error:
            return f"旧向量清理降级：{type(error).__name__}"
        return None

    def _parse(self, document: SourceDocument) -> tuple[ParsedElement, ...]:
        if document.format is DocumentFormat.PDF:
            ocr = select_ocr_engine(
                self.settings.ocr_backend,
                languages=self.settings.ocr_languages,
                executable=self.settings.tesseract_executable,
                tessdata_dir=self.settings.tesseract_tessdata_dir,
            )
            extractor = PdfExtractor(
                ocr,
                self.settings.ocr_dpi,
                media_dir=self.settings.corpus_root / ".secknow-media",
            )
            return extractor.to_elements(document, extractor.extract(document))
        if document.format is DocumentFormat.DOCX:
            if document.relative_path.startswith("uploads/"):
                return parse_docx(document)
            return self._prefer_unstructured(document, parse_docx)
        if document.format is DocumentFormat.MARKDOWN:
            if document.relative_path.startswith("uploads/"):
                # Preserve heading paths, fenced code and indentation in uploaded notes.
                return parse_markdown(document)
            return self._prefer_unstructured(document, parse_markdown)
        if document.format in {DocumentFormat.TEXT, DocumentFormat.PYTHON}:
            return parse_plain(document)
        raise ValueError(f"Unsupported document format: {document.format}")

    @staticmethod
    def _prefer_unstructured(
        document: SourceDocument,
        fallback: Callable[[SourceDocument], tuple[ParsedElement, ...]],
    ) -> tuple[ParsedElement, ...]:
        try:
            parsed = parse_with_unstructured(document)
            return parsed or fallback(document)
        except (RuntimeError, OSError, ValueError):
            return fallback(document)

    def _symbols(
        self,
        document: SourceDocument,
        elements: Sequence[ParsedElement],
    ) -> tuple[CodeSymbol, ...]:
        symbols: list[CodeSymbol] = []
        diagnostics: list[str] = []
        if document.format is DocumentFormat.PYTHON and elements:
            result = self.code_parser.parse_python(elements[0].element_id, elements[0].text)
            symbols.extend(result.symbols)
            diagnostics.extend(result.diagnostics)
        for element in elements:
            for language, code in self.code_parser.fenced_blocks(element.text):
                if language in {"python", "py"}:
                    result = self.code_parser.parse_python(element.element_id, code)
                elif language not in {"", "text", "plain"}:
                    result = self.code_parser.parse_tree_sitter(element.element_id, language, code)
                else:
                    continue
                symbols.extend(result.symbols)
                diagnostics.extend(result.diagnostics)
        return tuple(symbols)

    def _dense_embed(self, texts: Sequence[str]) -> np.ndarray:
        dense, _ = self.encoder.encode(texts)
        return dense
