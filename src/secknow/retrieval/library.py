"""Search local documents and an optional private study catalog."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, HttpUrl, TypeAdapter

from secknow.domain.ids import normalize_text, sha256_bytes, stable_id
from secknow.domain.models import Chunk, Citation, SearchHit, SearchResponse
from secknow.retrieval.questions import Focus, concept_matches, graph_support, library_focus
from secknow.retrieval.regroup import deduplicate
from secknow.retrieval.reranker import RankedChunk
from secknow.retrieval.service import RetrievalService
from secknow.stores.metadata import MetadataStore, segment_for_fts

_BOOK = re.compile(r"《([^《》\n]{1,160})》")
_PREFIX = re.compile(r"^(?:请问|请解释|请介绍|什么是|如何理解|解释一下|介绍一下|帮我查一下)\s*")
_SUFFIX = re.compile(r"(?:是什么意思|是什么|怎么理解|的定义|的含义|的区别|有什么区别)$")
_NOTE_PREFIX = "笔记:"


class Note(BaseModel, frozen=True):
    group: str
    title: str
    aliases: tuple[str, ...]
    summary: str
    example: str
    url: HttpUrl

    def to_chunk(self) -> Chunk:
        text = self.summary + "\n\n" + self.example
        digest = sha256_bytes(text.encode())
        source_id = stable_id("study", self.group, self.title)
        version = stable_id("version", source_id, digest, str(self.url))
        section = ("学习笔记", self.group)
        return Chunk(
            chunk_id=stable_id("chunk", source_id, version),
            source_id=source_id,
            source_version=version,
            text=text,
            content_sha256=digest,
            element_ids=(),
            order=0,
            token_count=len(segment_for_fts(text).split()) or 1,
            section_path=section,
            citation=Citation(
                source_id=source_id,
                source_version=version,
                title=self.title,
                url=self.url,
                section_path=section,
            ),
            metadata={"study_note": True},
        )


def study_notes(root: Path) -> tuple[Note, ...]:
    path = root / "study_notes.json"
    if not path.is_file():
        return ()
    return _read_notes(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _read_notes(path: Path, _mtime: int) -> tuple[Note, ...]:
    return TypeAdapter(tuple[Note, ...]).validate_json(path.read_bytes())


def _contains(text: str, term: str) -> bool:
    if term.isascii() and term[0].isalnum():
        return bool(re.search(r"(?<![a-z0-9_])" + re.escape(term) + r"(?![a-z0-9_])", text))
    return term in text


def _terms(text: str) -> list[str]:
    tokens = dict.fromkeys(segment_for_fts(text).split())
    return [term for term in tokens if len(term) > 1][:24]


def _notes(query: str, root: Path, *, browse: bool) -> list[SearchHit]:
    matches = []
    for note in study_notes(root):
        title = normalize_text(note.title).casefold()
        aliases = [alias.casefold() for alias in note.aliases]
        if browse and query == title:
            matches = [(1.0, note)]
            break
        if query == title or query in aliases:
            score = 1.0
        else:
            found = [alias for alias in aliases if _contains(query, alias)]
            if not found:
                continue
            coverage = max(len(term) for term in found) / len(query)
            score = min(0.99, 0.62 + 0.32 * coverage + 0.09 * (len(found) - 1))
        matches.append((score, note))
    matches.sort(key=lambda pair: -pair[0])
    return [
        SearchHit(
            chunk=note.to_chunk(),
            score=score,
            rank=rank,
            channels={"study": score},
            explanation=f"学习笔记 · {note.group}，附原始参考资料",
        )
        for rank, (score, note) in enumerate(matches[:None if browse else 3], 1)
    ]


def _book_hits(store: MetadataStore, title: str, phrase: str, limit: int) -> list[SearchHit]:
    # Scope before taking top K, so a popular title elsewhere cannot crowd it out.
    exact = store.book_passages(title, phrase, limit)
    scores = dict(store.search_fts(phrase, limit, title=title)) if phrase else {}
    chunks = store.get_chunks(list(scores))
    best = max(scores.values(), default=0.0) or 1.0
    exact_ids = {chunk.chunk_id for chunk in exact}
    chunks.update((chunk.chunk_id, chunk) for chunk in exact)
    hits: list[SearchHit] = []
    for chunk in chunks.values():
        matching = chunk.chunk_id in exact_ids
        lexical = scores.get(chunk.chunk_id, 0.0) / best
        hits.append(
            SearchHit(
                chunk=chunk,
                score=0.7 * matching + 0.3 * lexical,
                rank=len(hits) + 1,
                channels={"bm25": scores.get(chunk.chunk_id, 0.0)},
                explanation=f"限定《{title}》" + (" · 原文短语匹配" if matching and phrase else ""),
            )
        )
    return hits


@dataclass(frozen=True)
class _Match:
    hit: SearchHit
    score: float


def _rank_documents(hits: tuple[SearchHit, ...], phrase: str) -> list[SearchHit]:
    terms = _terms(phrase)
    matches = []
    for hit in hits:
        chunk = hit.chunk
        title = " ".join((chunk.citation.title, *chunk.section_path)).casefold()
        body = normalize_text(chunk.text).casefold()
        covered = sum(_contains(title + "\n" + body, term) for term in terms)
        fraction = covered / len(terms) if terms else 0.0
        header = _contains(title, phrase)
        exact = header or _contains(body, phrase)
        score = 0.63 * hit.score + 0.16 * fraction + 0.14 * exact + 0.07 * header
        matches.append(_Match(hit, score))
    ranked = sorted(matches, key=lambda item: -item.score)
    return [m.hit.model_copy(update={"score": m.score}) for m in ranked]


def _select(hits: list[SearchHit], limit: int, *, diversify: bool) -> tuple[SearchHit, ...]:
    lookup = {hit.chunk.chunk_id: hit for hit in hits}
    unique = deduplicate([RankedChunk(h.chunk, h.score, h.score) for h in hits])
    counts: dict[str, int] = {}
    remaining = list(unique)
    selected: list[SearchHit] = []

    def priority(item: RankedChunk) -> float:
        repeats = counts.get(item.chunk.source_id, 0) if diversify else 0
        return item.score / (1.0 + 0.12 * repeats)

    while remaining and len(selected) < limit:
        chosen = max(remaining, key=priority)
        remaining.remove(chosen)
        hit = lookup[chosen.chunk.chunk_id]
        selected.append(hit.model_copy(update={"score": priority(chosen), "rank": len(selected)+1}))
        key = chosen.chunk.source_id
        counts[key] = counts.get(key, 0) + 1
    return tuple(selected)


def search_library(
    service: RetrievalService,
    query: str,
    top_k: int | None = None,
    *,
    include_notes: bool = True,
    plan: Focus | None = None,
) -> SearchResponse:
    started = time.perf_counter()
    limit = top_k if top_k is not None else service.settings.result_top_k
    cleaned = normalize_text(query).strip()
    if not cleaned or not 1 <= limit <= 50:
        raise ValueError("请输入查询内容，结果数量应为 1 到 50")
    book = _BOOK.search(cleaned)
    browse = cleaned.startswith(_NOTE_PREFIX)
    if book:
        left = cleaned[: book.start()].strip().removesuffix("在")
        right = re.sub(r"^(?:里面的|里的|中的|中关于|里|的)", "", cleaned[book.end() :].strip())
        cleaned = (left + " " + right).strip()
    if browse:
        cleaned = cleaned.removeprefix(_NOTE_PREFIX).strip()
    original = cleaned.strip(" ?！!。")
    core = original if browse else _SUFFIX.sub("", _PREFIX.sub("", original)).strip() or original
    warnings: tuple[str, ...] = ()
    pool = max(limit * 3, 24)
    if book:
        title = book.group(1).strip()
        if not title:
            raise ValueError("书名不能为空")
        hits = _book_hits(service.store, title, core, pool)
        if not hits:
            warnings = (f"在《{title}》中未找到匹配内容，可去掉书名号扩大检索范围。",)
    else:
        if not core:
            raise ValueError("请输入关键词")
        plan = plan or library_focus(service, query)
        lookup = plan.stem if plan else core.casefold()
        hits = _notes(lookup, service.settings.data_root, browse=browse) if include_notes else []
        if not browse:
            seek = " ".join(plan.terms) if plan else core
            response = service.search(seek, min(50, pool))
            warnings = response.warnings
            documents = _rank_documents(response.hits, seek.casefold())
            if plan:
                documents = concept_matches(service, documents, plan)
                documents = graph_support(service, documents, plan)
            hits += documents
    results = _select(hits, limit, diversify=not book)
    return SearchResponse(
        query=query.strip(),
        mode=service.settings.mode.value,
        hits=results,
        elapsed_ms=(time.perf_counter() - started) * 1000,
        ranking_score_calibrated=False,
        warnings=warnings,
    )
