"""Class notes have their own database. Only published revisions enter its FTS index."""

from __future__ import annotations

import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from secknow.domain.ids import normalize_text, sha256_bytes
from secknow.domain.models import Chunk, Citation, SearchHit
from secknow.stores.metadata import segment_for_fts

Status = Literal["pending", "published", "returned"]
TOPICS = ("网络基础", "浏览器与 HTTP", "操作系统", "编程与数据", "数据库", "安全与运维", "其他")
_FIELDS = "n.id, n.title, n.topic, n.author, n.body, n.updated_at, n.revision"
PAGE_SIZE = 12


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=100)
    author: str = Field(default="", max_length=32)
    topic: str = Field(max_length=40)
    body: str = Field(min_length=1, max_length=20_000)
    receipt: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{32}$")

    @field_validator("title", "author", "topic", mode="before")
    @classmethod
    def trim_label(cls, value: Any) -> Any:
        # Indentation and trailing newlines in the body are part of the author's note.
        return value.strip() if isinstance(value, str) else value

    @field_validator("topic")
    @classmethod
    def known_topic(cls, value: str) -> str:
        if value not in TOPICS:
            raise ValueError("请选择已有主题")
        return value

    @field_validator("title", "author")
    @classmethod
    def single_line(cls, value: str) -> str:
        if len(value.splitlines()) > 1 or "\t" in value:
            raise ValueError("标题和署名请使用单行文字")
        return value

    @field_validator("title", "author", "body")
    @classmethod
    def printable(cls, value: str) -> str:
        if any(ord(c) < 32 and c not in "\r\n\t" for c in value):
            raise ValueError("含不可见控制字符")
        return value.replace("\r\n", "\n").replace("\r", "\n")

    @field_validator("body")
    @classmethod
    def meaningful(cls, value: str) -> str:
        if not any(c.isalnum() for c in value):
            raise ValueError("请填写笔记内容")
        lines = [line.strip() for line in value.splitlines() if line.strip()]
        if len(lines) >= 64 and len(set(lines)) == 1:
            raise ValueError("正文只有同一行重复出现，请检查笔记")
        return value


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    action: Literal["publish", "return", "withdraw"]
    revision: int = Field(ge=1, le=2**31 - 1)
    feedback: str = Field(default="", max_length=500)


class Conflict(ValueError):
    pass


def _digest(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


class Notebook:
    def __init__(self, data_root: Path) -> None:
        self.path = data_root / "class-notes.sqlite3"

    @contextmanager
    def _db(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db(write=True) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS notes(
                    id INTEGER PRIMARY KEY,
                    receipt_hash TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL, author TEXT NOT NULL, topic TEXT NOT NULL,
                    body TEXT NOT NULL, digest TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending','published','returned')),
                    revision INTEGER NOT NULL DEFAULT 1,
                    feedback TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS unique_active_note ON notes(digest)
                WHERE status IN ('pending','published')
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS notes_queue ON notes(status, updated_at DESC)
            """)
            db.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS note_search USING fts5(title, body)
            """)

    def submit(self, draft: Draft) -> str:
        receipt = draft.receipt or secrets.token_urlsafe(24)
        digest = _digest(normalize_text(draft.body))
        values = (
            draft.title,
            draft.author or "匿名同学",
            draft.topic,
            draft.body,
            digest,
            datetime.now(UTC).isoformat(),
            _digest(receipt),
        )
        with self._db(write=True) as db:
            if db.execute(
                "SELECT 1 FROM notes WHERE digest=? AND status!='returned'", (digest,)
            ).fetchone():
                raise Conflict("相同正文已提交或已发布，请勿重复投稿。")
            if draft.receipt is None:
                db.execute(
                    """INSERT INTO notes(title,author,topic,body,digest,updated_at,
                       receipt_hash,status) VALUES(?,?,?,?,?,?,?,'pending')""",
                    values,
                )
            else:
                updated = db.execute(
                    """UPDATE notes SET title=?,author=?,topic=?,body=?,digest=?,
                       updated_at=?,status='pending',feedback='',revision=revision+1
                       WHERE receipt_hash=? AND status='returned'""",
                    values,
                )
                if not updated.rowcount:
                    raise Conflict("回执无效或该稿件当前不能修改，请重新查询进度。")
        return receipt

    def status(self, receipt: str) -> dict[str, Any] | None:
        with self._db() as db:
            row = db.execute(
                f"SELECT {_FIELDS}, n.status, n.feedback FROM notes n WHERE n.receipt_hash=?",
                (_digest(receipt),),
            ).fetchone()
        return dict(row) if row else None

    def page(
        self, status: Status, offset: int, query: str = "", *, review: bool = False
    ) -> dict[str, Any]:
        if not review and status != "published":
            raise ValueError("未发布的内容不能公开访问")
        fields = _FIELDS + (", n.status, n.feedback" if review else "")
        # Literal matching keeps punctuation, code snippets and partial Chinese words.
        where = "WHERE n.status=?"
        params: list[str] = [status]
        for term in dict.fromkeys(query.split()):
            where += """ AND (instr(lower(n.title),lower(?)) OR instr(lower(n.topic),lower(?))
                        OR instr(lower(n.author),lower(?)) OR instr(lower(n.body),lower(?)))"""
            params.extend([term] * 4)
        ordering = "n.updated_at DESC,n.id DESC"
        rank_args: tuple[str, ...] = ()
        if query:
            ordering = (
                "(lower(n.title)=lower(?)) DESC,(instr(lower(n.title),lower(?))>0) DESC," + ordering
            )
            rank_args = (query, query)
        with self._db() as db:
            total = db.execute(f"SELECT count(*) FROM notes n {where}", params).fetchone()[0]
            rows = db.execute(
                f"SELECT {fields} FROM notes n {where} ORDER BY {ordering} LIMIT ? OFFSET ?",
                (*params, *rank_args, PAGE_SIZE, offset),
            ).fetchall()
        return {"items": [dict(row) for row in rows], "total": total, "page_size": PAGE_SIZE}

    def decide(self, note_id: int, decision: Decision) -> None:
        publish = decision.action == "publish"
        expected = "published" if decision.action == "withdraw" else "pending"
        if not publish and not decision.feedback:
            raise Conflict("请填写给同学的修改意见。")
        with self._db(write=True) as db:
            note = db.execute(
                "SELECT * FROM notes WHERE id=? AND revision=? AND status=?",
                (note_id, decision.revision, expected),
            ).fetchone()
            if not note:
                raise Conflict("稿件已更新，请刷新后重新核对。")
            if publish:
                if _digest(normalize_text(note["body"])) != note["digest"]:
                    raise Conflict("正文校验未通过，无法发布。")
                db.execute(
                    "INSERT INTO note_search(rowid,title,body) VALUES(?,?,?)",
                    (note_id, segment_for_fts(note["title"]), segment_for_fts(note["body"])),
                )
            elif decision.action == "withdraw":
                db.execute("DELETE FROM note_search WHERE rowid=?", (note_id,))
            db.execute(
                """UPDATE notes SET status=?, feedback=?,updated_at=?,revision=revision+1
                   WHERE id=?""",
                (
                    "published" if publish else "returned",
                    "" if publish else decision.feedback,
                    datetime.now(UTC).isoformat(),
                    note_id,
                ),
            )

    @staticmethod
    def _chunk(row: sqlite3.Row) -> Chunk:
        source = f"class:{row['id']}"
        version = f"{source}:{row['revision']}"
        section = ("同学投稿", row["topic"], row["author"])
        return Chunk(
            chunk_id=version,
            source_id=source,
            source_version=version,
            text=row["body"],
            content_sha256=_digest(row["body"]),
            element_ids=(),
            order=0,
            token_count=max(1, len(row["body"].split())),
            section_path=section,
            citation=Citation(
                source_id=source, source_version=version, title=row["title"], section_path=section
            ),
            metadata={"class_note": True},
        )

    def published_chunk(self, chunk_id: str) -> Chunk | None:
        if not chunk_id.startswith("class:") or not self.path.is_file():
            return None
        with self._db() as db:
            row = db.execute(
                f"SELECT {_FIELDS} FROM notes n WHERE n.status='published' "
                "AND 'class:' || n.id || ':' || n.revision=?",
                (chunk_id,),
            ).fetchone()
        return self._chunk(row) if row else None

    def search(self, query: str) -> list[SearchHit]:
        if not self.path.is_file():
            return []
        terms = list(dict.fromkeys(segment_for_fts(query.casefold().replace('"', " ")).split()))[
            :16
        ]
        if not terms:
            return []
        expression = " OR ".join(f'"{term}"' for term in terms)
        with self._db() as db:
            rows = db.execute(
                f"""SELECT {_FIELDS}, bm25(note_search, 3.0, 1.0) AS score
                    FROM note_search JOIN notes n ON n.id=note_search.rowid
                    WHERE note_search MATCH ? AND n.status='published'
                    ORDER BY score, n.id LIMIT 8""",
                (expression,),
            ).fetchall()
        hits = []
        for rank, row in enumerate(rows, 1):
            text = (row["title"] + "\n" + row["body"]).casefold()
            coverage = sum(term in text for term in terms) / len(terms)
            exact = query.casefold() in row["title"].casefold()
            score = 0.25 / rank + 0.48 * coverage + 0.24 * exact
            hits.append(
                SearchHit(
                    chunk=self._chunk(row),
                    rank=rank,
                    score=score,
                    channels={"class_notes": -float(row["score"])},
                    explanation="同学投稿 · 已审核 · " + row["author"],
                )
            )
        return hits
