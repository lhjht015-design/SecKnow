from __future__ import annotations

import json
import mimetypes
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from secknow.config import Settings
from secknow.ingestion.discovery import MEDIA_TYPES


def resolve_corpus_path(
    settings: Settings,
    relative_path: str,
    *,
    require_file: bool | None = None,
) -> Path:
    relative = Path(relative_path.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise HTTPException(status_code=400, detail="path must be corpus-relative")
    root = settings.corpus_root.resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise HTTPException(status_code=400, detail="path escapes the corpus root") from error
    if not candidate.exists():
        raise HTTPException(status_code=404, detail="corpus path not found")
    if require_file is True and not candidate.is_file():
        raise HTTPException(status_code=400, detail="path must identify a file")
    if require_file is False and not candidate.is_dir():
        raise HTTPException(status_code=400, detail="path must identify a directory")
    return candidate


def parse_json_fields(row: dict[str, Any]) -> dict[str, Any]:
    output = dict(row)
    for key in ("payload_json", "metadata_json", "manifest_json"):
        if key in output:
            raw = output.pop(key)
            try:
                output[key.removesuffix("_json")] = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                output[key.removesuffix("_json")] = None
    return output


def media_type_for(path: Path) -> str:
    return MEDIA_TYPES.get(path.suffix.casefold()) or (
        mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    )
