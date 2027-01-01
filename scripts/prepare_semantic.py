"""User-initiated setup for the pinned BGE-M3 model. See logs/semantic-setup.log."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def run() -> None:
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    os.environ.setdefault("UV_CACHE_DIR", str(root / ".uv-cache"))
    os.environ.setdefault("UV_PYTHON_INSTALL_DIR", str(root / ".uv-python"))
    if not importlib.util.find_spec("FlagEmbedding"):
        subprocess.run(
            [
                "uv",
                "sync",
                "--inexact",
                "--frozen",
                "--no-dev",
                "--extra",
                "ocr",
                "--extra",
                "semantic",
            ],
            check=True,
        )
    import numpy as np

    from secknow.config import get_settings
    from secknow.models.bge import BgeM3Encoder, model_directory_ready
    from secknow.stores.metadata import MetadataStore

    settings = get_settings()
    if not model_directory_ready(settings.bge_model_path):
        subprocess.run([sys.executable, "scripts/download_models.py", "bge-m3"], check=True)
    store = MetadataStore(settings.database_path)
    version = store.get_setting("active_tfidf_version")
    if not version:
        print("Ready. New uploads will be embedded during ingestion.")
        return
    encoder = BgeM3Encoder(
        settings.bge_model_path,
        settings.device,
        settings.embedding_batch_size,
        cache_dir=settings.data_root / "embeddings/bge-m3",
        model_revision=settings.bge_model_revision,
    )
    chunks = store.active_chunks()
    if not chunks:
        return
    blocks = []
    for start in range(0, len(chunks), 128):
        matrix, _ = encoder.encode([c.text for c in chunks[start : start + 128]])
        blocks.append(matrix)
        print(f"{min(start + 128, len(chunks))}/{len(chunks)}", flush=True)
    folder = settings.data_root / "dense"
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=folder) as staging:
        path = Path(staging) / "vectors.npz"
        np.savez(path, chunk_ids=[c.chunk_id for c in chunks], matrix=np.vstack(blocks))
        if store.get_setting("active_tfidf_version") != version:
            raise RuntimeError("The library changed. Retry after indexing finishes.")
        path.replace(folder / f"{version}.npz")
    print("Local semantic index ready.")


if __name__ == "__main__":
    run()
