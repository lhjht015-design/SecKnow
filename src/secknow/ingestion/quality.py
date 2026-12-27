"""Conservative checks for files submitted through the library upload form."""

from __future__ import annotations

import codecs
import zipfile
from pathlib import Path

from secknow.domain.models import DocumentFormat
from secknow.ingestion.discovery import MAGIC, SUPPORTED_FORMATS


def validate_upload(path: Path, suffix: str) -> None:
    with path.open("rb") as stream:
        header = stream.read(16)
        if suffix in MAGIC and not header.startswith(MAGIC[suffix]):
            raise ValueError(f"文件内容与 {suffix} 格式不符")
        if suffix == ".pdf":
            stream.seek(max(0, path.stat().st_size - 4096))
            if b"%%EOF" not in stream.read():
                raise ValueError("PDF 缺少结束标记，请检查文件是否完整")
            return
        if suffix == ".docx":
            try:
                with zipfile.ZipFile(path) as archive:
                    entries = set(archive.namelist())
                    if not {"[Content_Types].xml", "word/document.xml"} <= entries:
                        raise ValueError("缺少 DOCX 文档结构")
            except zipfile.BadZipFile as error:
                raise ValueError("DOCX 压缩包已损坏") from error
            return

        if header.startswith((b"PK\x03\x04", b"%PDF-", b"\x89PNG", b"\x7fELF")):
            raise ValueError("文本扩展名与文件内容不符")
        # Decode BOM-marked text before checking NULs. Preserve legacy local encodings.
        encoding = "utf-8-sig"
        if header.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            encoding = "utf-32"
        elif header.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            encoding = "utf-16"
        decoder = codecs.getincrementaldecoder(encoding)(errors="surrogateescape")
        stream.seek(0)
        has_content = False
        while True:
            block = stream.read(128 * 1024)
            text = decoder.decode(block, final=not block)
            if "\x00" in text:
                raise ValueError("文本含空字符，请检查编码或导出为 UTF-8")
            has_content |= bool(text.strip())
            if not block:
                break
        if not has_content:
            raise ValueError("文档只含空白字符")

    # Only reject a file that consists entirely of one repeated, non-trivial line.
    # Never reject similar subjects, writing styles, recurring headers or shared quotes.
    if (
        SUPPORTED_FORMATS[suffix] in {DocumentFormat.MARKDOWN, DocumentFormat.TEXT}
        and 1024 <= path.stat().st_size <= 4 * 1024 * 1024
    ):
        lines = path.read_text(encoding=encoding, errors="surrogateescape").splitlines()
        first = ""
        count = 0
        for line in lines:
            value = line.strip()
            if not value:
                continue
            if first and first != value:
                return
            first = value
            count += 1
        if count >= 64 and len(first) >= 8:
            raise ValueError("整份文档只有同一行重复出现，请检查后重新上传")
