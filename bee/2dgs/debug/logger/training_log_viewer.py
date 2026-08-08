from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response


class JsonlTailReader:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.position = 0
        self.partial = b""
        self.file_identity: tuple[int, int] | None = None

    def reset(self) -> None:
        self.position = 0
        self.partial = b""
        self.file_identity = None

    def read_new(self) -> tuple[list[dict[str, Any]], bool]:
        if not self.path.exists():
            return [], False

        stat = self.path.stat()
        identity = (stat.st_dev, stat.st_ino)
        was_reset = False

        if self.file_identity is None:
            self.file_identity = identity
        elif identity != self.file_identity or stat.st_size < self.position:
            self.reset()
            self.file_identity = identity
            was_reset = True

        with self.path.open("rb") as handle:
            handle.seek(self.position)
            chunk = handle.read()
            self.position = handle.tell()

        if not chunk:
            return [], was_reset

        payload = self.partial + chunk
        lines = payload.split(b"\n")
        self.partial = lines.pop()
        records: list[dict[str, Any]] = []

        for raw_line in lines:
            raw_line = raw_line.strip()
            if not raw_line:
                continue

            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError:
                continue

            if isinstance(record, dict) and "iteration" in record:
                records.append(record)

        return records, was_reset


class TrainingLogStore:
    def __init__(self, max_records: int) -> None:
        self.records: deque[dict[str, Any]] = deque(maxlen=max(int(max_records), 1))
        self.lock = threading.RLock()
        self.revision = 0

    def replace(self, records: list[dict[str, Any]]) -> None:
        with self.lock:
            self.records.clear()
            self.records.extend(records)
            self.revision += 1

    def append(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        with self.lock:
            self.records.extend(records)
            self.revision += 1

    def snapshot(self) -> tuple[list[dict[str, Any]], int]:
        with self.lock:
            return list(self.records), self.revision


class TrainingLogViewer:
    def __init__(
        self, 
        *, 
        log_path: str | Path, 
        html_path: str | Path, 
        js_path: str | Path | None = None,
        host: str = "0.0.0.0", 
        port: int = 8090, 
        poll_seconds: float = 0.5, 
        max_records: int = 10000
    ) -> None:
        self.log_path = Path(log_path).expanduser().resolve()
        self.html_path = Path(html_path).expanduser().resolve()
        self.js_path = self.html_path.with_suffix(".js") if js_path is None else Path(js_path).expanduser().resolve()
        self.host = host
        self.port = int(port)
        self.poll_seconds = max(float(poll_seconds), 0.05)
        self.max_records = max(int(max_records), 1)

        self.reader = JsonlTailReader(self.log_path)
        self.store = TrainingLogStore(self.max_records)
        self._stop_event = threading.Event()
        self._watch_thread: threading.Thread | None = None
        self._server = None
        self._server_thread: threading.Thread | None = None
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._subscriber_queues: set[asyncio.Queue[dict[str, Any]]] = set()
        self._subscriber_lock = threading.Lock()
        self._error_lock = threading.Lock()
        self._last_error: str | None = None
        self._last_update_time: float | None = None

    def _bootstrap_state(self) -> dict[str, Any]:
        records, revision = self.store.snapshot()
        with self._error_lock:
            error = self._last_error

        return {
            "records": records,
            "record_count": len(records),
            "latest_iteration": records[-1].get("iteration") if records else None,
            "revision": revision,
            "max_records": self.max_records,
            "log_path": str(self.log_path),
            "log_exists": self.log_path.exists(),
            "last_update_time": self._last_update_time,
            "error": error
        }

    def _broadcast_in_event_loop(self, message: dict[str, Any]) -> None:
        for outgoing in tuple(self._subscriber_queues):
            if outgoing.full():
                while not outgoing.empty():
                    try:
                        outgoing.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                try:
                    outgoing.put_nowait({"type": "resync"})
                except asyncio.QueueFull:
                    pass
                continue

            try:
                outgoing.put_nowait(message)
            except asyncio.QueueFull:
                pass

    def _publish(self, message: dict[str, Any]) -> None:
        event_loop = self._event_loop
        if event_loop is None:
            return

        try:
            event_loop.call_soon_threadsafe(self._broadcast_in_event_loop, message)
        except RuntimeError:
            pass

    def _watch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                records, was_reset = self.reader.read_new()

                if was_reset:
                    self.store.replace(records)
                    self._last_update_time = time.time() if records else None
                    self._publish({"type": "resync"})
                elif records:
                    self.store.append(records)
                    self._last_update_time = time.time()
                    self._publish({"type": "records", "records": records})

                with self._error_lock:
                    self._last_error = None
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                with self._error_lock:
                    self._last_error = message
                self._publish({"type": "error", "message": message})

            self._stop_event.wait(self.poll_seconds)

    def _load_initial_records(self) -> None:
        records, _ = self.reader.read_new()
        self.store.replace(records)
        if records:
            self._last_update_time = time.time()

    def start(self) -> None:
        if self._server_thread is not None:
            return
        if not self.html_path.exists():
            raise FileNotFoundError(self.html_path)
        if not self.js_path.exists():
            raise FileNotFoundError(self.js_path)

        self._load_initial_records()
        html = self.html_path.read_text(encoding="utf-8")
        javascript = self.js_path.read_text(encoding="utf-8")
        app = FastAPI()

        @app.get("/")
        async def index() -> HTMLResponse:
            return HTMLResponse(html)

        @app.get("/training_log_viewer.js")
        async def viewer_javascript() -> Response:
            return Response(javascript, media_type="application/javascript", headers={"Cache-Control": "no-store"})

        @app.get("/api/bootstrap")
        async def bootstrap() -> dict[str, Any]:
            return self._bootstrap_state()

        @app.websocket("/ws/log")
        async def log_socket(websocket: WebSocket) -> None:
            await websocket.accept()
            self._event_loop = asyncio.get_running_loop()
            outgoing: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)

            with self._subscriber_lock:
                self._subscriber_queues.add(outgoing)

            async def receive_until_disconnect() -> None:
                while True:
                    await websocket.receive()

            async def send_messages() -> None:
                while True:
                    await websocket.send_json(await outgoing.get())

            receiver = asyncio.create_task(receive_until_disconnect())
            sender = asyncio.create_task(send_messages())

            try:
                done, pending = await asyncio.wait({receiver, sender}, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                results = await asyncio.gather(*done, *pending, return_exceptions=True)
                for result in results:
                    if isinstance(result, WebSocketDisconnect):
                        continue
                    if isinstance(result, Exception):
                        raise result
            except WebSocketDisconnect:
                pass
            finally:
                receiver.cancel()
                sender.cancel()
                with self._subscriber_lock:
                    self._subscriber_queues.discard(outgoing)

        config = uvicorn.Config(
            app, host=self.host, port=self.port, log_level="info", access_log=True,
            ws="websockets", lifespan="off"
        )
        self._server = uvicorn.Server(config)
        self._server_thread = threading.Thread(target=self._server.run, name="training-log-viewer-server", daemon=True)
        self._server_thread.start()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and self._server_thread.is_alive() and not bool(getattr(self._server, "started", False)):
            time.sleep(0.01)

        if not self._server_thread.is_alive():
            raise RuntimeError("Training log viewer server exited during startup")

        self._stop_event.clear()
        self._watch_thread = threading.Thread(target=self._watch_loop, name="training-log-viewer-watcher", daemon=True)
        self._watch_thread.start()
        print(f"Training log viewer: http://{self.host}:{self.port}")

    def stop(self) -> None:
        self._stop_event.set()

        if self._watch_thread is not None:
            self._watch_thread.join(timeout=2.0)

        if self._server is not None:
            self._server.should_exit = True

        if self._server_thread is not None:
            self._server_thread.join(timeout=3.0)

        with self._subscriber_lock:
            self._subscriber_queues.clear()

        self._watch_thread = None
        self._server = None
        self._server_thread = None
        self._event_loop = None

    def is_running(self) -> bool:
        return self._server_thread is not None and self._server_thread.is_alive()


def run(
    log_path: str | Path, 
    *, 
    html_path: str | Path, 
    js_path: str | Path | None = None,
    host: str = "0.0.0.0", 
    port: int = 8090, 
    poll_seconds: float = 0.5, 
    max_records: int = 10000
) -> None:
    viewer = TrainingLogViewer(
        log_path=log_path, 
        html_path=html_path, 
        js_path=js_path, 
        host=host, 
        port=port,
        poll_seconds=poll_seconds, 
        max_records=max_records
    )
    viewer.start()

    try:
        while viewer.is_running():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        viewer.stop()


def main() -> None:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Live browser dashboard for 2DGS training JSONL logs")
    parser.add_argument("log_path", type=Path)
    parser.add_argument("--html", type=Path, default=base / "training_log_viewer.html")
    parser.add_argument("--js", type=Path, default=base / "training_log_viewer.js")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--poll-seconds", type=float, default=0.5)
    parser.add_argument("--max-records", type=int, default=10000)
    arguments = parser.parse_args()
    run(
        arguments.log_path, html_path=arguments.html, js_path=arguments.js, host=arguments.host,
        port=arguments.port, poll_seconds=arguments.poll_seconds, max_records=arguments.max_records
    )


if __name__ == "__main__":
    main()
