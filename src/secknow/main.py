from __future__ import annotations

import os
import time
from pathlib import Path
from threading import Thread
from uuid import UUID

import uvicorn

from secknow.api.app import create_app
from secknow.config import get_settings

app = create_app()


def run() -> None:
    settings = get_settings()
    if instance := os.environ.get("SECKNOW_LAUNCH_ID"):
        # A unique per-launch signal lets Windows stop the embedded worker and
        # only the Edge0 child owned by this instance, even when PIDs are reused.
        signal = Path("run") / f"{UUID(instance).hex}.stop"
        server = uvicorn.Server(
            uvicorn.Config(
                app, host=settings.host, port=settings.port, proxy_headers=False, access_log=False
            )
        )

        def watch_shutdown() -> None:
            while not server.should_exit:
                if signal.is_file():
                    server.should_exit = True
                    return
                time.sleep(0.4)

        Thread(target=watch_shutdown, name="launcher", daemon=True).start()
        try:
            server.run()
        finally:
            signal.unlink(missing_ok=True)
        return
    uvicorn.run(
        "secknow.main:app",
        host=settings.host,
        port=settings.port,
        workers=settings.workers,
        reload=False,
        proxy_headers=False,
        access_log=True,
    )


if __name__ == "__main__":
    run()
