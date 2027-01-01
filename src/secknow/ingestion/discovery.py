from __future__ import annotations

import mimetypes
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from secknow.domain.ids import sha256_file, stable_id
from secknow.domain.models import DocumentFormat, SourceDocument

SUPPORTED_FORMATS = {
    ".pdf": DocumentFormat.PDF,
    ".docx": DocumentFormat.DOCX,
    ".txt": DocumentFormat.TEXT,
    ".text": DocumentFormat.TEXT,
    ".py": DocumentFormat.PYTHON,
    ".md": DocumentFormat.MARKDOWN,
    ".markdown": DocumentFormat.MARKDOWN,
}
MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".text": "text/plain",
    ".py": "text/x-python",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
}
MAGIC = {
    ".pdf": b"%PDF-",
    ".docx": b"PK\x03\x04",
}
PIPELINE_VERSION = "pipeline-v2"

# Plain-text exports only. Source files are read as text and never executed.
for _extension in (".log", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml", ".rst",
                   ".sql", ".java", ".c", ".cpp", ".js", ".ts", ".go", ".rs"):
    SUPPORTED_FORMATS[_extension] = DocumentFormat.TEXT
    MEDIA_TYPES[_extension] = "text/plain"


def indexable_files(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.casefold() in SUPPORTED_FORMATS else []
    iterator = path.rglob("*") if recursive else path.glob("*")
    return sorted(
        item
        for item in iterator
        if item.is_file() and item.suffix.casefold() in SUPPORTED_FORMATS
        and ".secknow-media" not in item.parts
    )


def document_version(relative: str, digest: str) -> tuple[str, str]:
    source_id = stable_id("document", relative.casefold())
    return source_id, stable_id("version", source_id, digest, PIPELINE_VERSION)


class UnsafeCorpusPath(ValueError):
    pass


class UnsupportedDocument(ValueError):
    pass


class DocumentDiscovery:
    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)

    def validate_path(self, path: Path) -> Path:
        if path.is_symlink():
            raise UnsafeCorpusPath(f"Symbolic links are not accepted: {path}")
        resolved = path.resolve(strict=True)
        try:
            resolved.relative_to(self.root)
        except ValueError as error:
            raise UnsafeCorpusPath(f"Path leaves corpus root: {path}") from error
        if not resolved.is_file():
            raise UnsafeCorpusPath(f"Not a regular file: {path}")
        return resolved

    def discover(self) -> list[SourceDocument]:
        return list(self.iter_documents())

    def iter_documents(self) -> Iterator[SourceDocument]:
        paths = sorted(self._iter_candidates(), key=lambda path: path.as_posix().casefold())
        for path in paths:
            try:
                yield self.inspect(path)
            except (OSError, UnsupportedDocument, UnsafeCorpusPath):
                continue

    def _iter_candidates(self) -> Iterator[Path]:
        for path in self.root.rglob("*"):
            if (path.is_file() and path.suffix.casefold() in SUPPORTED_FORMATS
                    and ".secknow-media" not in path.parts):
                yield path

    def inspect(self, path: Path) -> SourceDocument:
        resolved = self.validate_path(path)
        suffix = resolved.suffix.casefold()
        if suffix not in SUPPORTED_FORMATS:
            raise UnsupportedDocument(f"Unsupported extension: {suffix}")
        self._verify_magic(resolved, suffix)
        relative = resolved.relative_to(self.root).as_posix()
        digest = sha256_file(resolved)
        if (
            relative.startswith("uploads/")
            and re.match(r"^[a-f0-9]{64}-", resolved.name)
            and not resolved.name.startswith(digest + "-")
        ):
            raise UnsafeCorpusPath(f"上传后文件内容发生变化，请重新上传：{resolved.name}")
        stat = resolved.stat()
        source_id, version_id = document_version(relative, digest)
        title = resolved.stem
        if relative.startswith("uploads/"):
            title = title.removeprefix(digest + "-")
        media_type = MEDIA_TYPES.get(suffix) or mimetypes.guess_type(resolved.name)[0]
        return SourceDocument(
            source_id=source_id,
            version_id=version_id,
            title=title,
            relative_path=relative,
            absolute_path=str(resolved),
            format=SUPPORTED_FORMATS[suffix],
            media_type=media_type or "application/octet-stream",
            size_bytes=stat.st_size,
            sha256=digest,
            modified_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
            metadata={"pipeline_version": PIPELINE_VERSION},
        )

    @staticmethod
    def _verify_magic(path: Path, suffix: str) -> None:
        expected = MAGIC.get(suffix)
        if expected is None:
            return
        with path.open("rb") as stream:
            header = stream.read(len(expected))
        if header != expected:
            raise UnsupportedDocument(f"File signature does not match {suffix}: {path.name}")

    def llamaindex_documents(self, paths: list[Path]) -> list[object]:
        try:
            from llama_index.core import SimpleDirectoryReader
        except ImportError as error:
            raise RuntimeError("Install SecKnow with the 'parse' extra for LlamaIndex") from error
        safe_paths = [str(self.validate_path(path)) for path in paths]
        return list(SimpleDirectoryReader(input_files=safe_paths).load_data())
