"""A small web server on this computer only. Standard library; no data leaves the machine.

It serves one or several mosaics. The engine runs on a mosaic when it is first chosen; two stay in memory.
"""

from __future__ import annotations

import json
import threading
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from ..classes import CLASSES, COLOURS, WATER_CLASSES
from ..engine import Engine
from ..labels import Discs

STATIC = Path(__file__).parent / "static"
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}
MAX_BODY = 5_000_000
PAGE = (250, 246, 243)  # background of the page, BGR


def _png(rgba: np.ndarray) -> bytes:
    return cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 4])[1].tobytes()


def _ramp(value: np.ndarray, water: np.ndarray, colour) -> bytes:
    """White to a colour for values 0 to 1, transparent outside the water."""
    v = np.clip(value, 0, 1)[..., None]
    return _png(np.dstack([(1 - v) * 255 + v * np.array(colour), 255.0 * water]).astype(np.uint8))


class State:
    """An open scene. One lock: requests that change the map run one after the other."""

    def __init__(self, engine: Engine, name: str, out: str, discs: Discs | None = None):
        self.m, self.name, self.out, self.lock = engine, name, out, threading.RLock()
        rgb = cv2.cvtColor(engine.scene.rgb, cv2.COLOR_RGB2BGR)
        _, lab, stats, _ = cv2.connectedComponentsWithStats((~engine.scene.valid).astype(np.uint8), connectivity=4)
        empty = stats[:, 4] > 2000  # smaller holes are deep shadows of trees and rocks
        empty[0] = False
        rgb[empty[lab]] = PAGE
        self.photo = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        self.version, self.fixed = 0, {}
        self.discs = discs or Discs(np.empty((0, 4)))
        if len(self.discs):
            engine.correct(self.discs)
        self.result = engine.result()

    def info(self) -> dict:
        s = self.m.scene
        classes = [dict(code=c, name=CLASSES[c], colour="#" + bytes(COLOURS[c]).hex()) for c in WATER_CLASSES]
        return dict(
            name=self.name,
            width=s.shape[1],
            height=s.shape[0],
            res=s.res,
            origin=[s.transform.c, s.transform.f],
            crs=s.crs.to_string() if s.crs else None,
            classes=classes,
            experts=list(self.m.experts),
            seconds=self.m.seconds,
            version=self.version,
            areas=self.result["areas"],
            discs=self.discs.data.tolist(),
        )

    def update(self, rows) -> dict:
        h, w = self.m.scene.shape

        def ok(r):
            return len(r) == 4 and 0 <= r[0] < w and 0 <= r[1] < h and 1 <= r[2] <= 200 and r[3] in WATER_CLASSES

        with self.lock:
            self.discs = Discs(np.array([r for r in rows if ok(r)], float).reshape(-1, 4))
            self.m.correct(self.discs)
            self.result, self.version = self.m.result(), self.version + 1
            return self.info()

    def layer(self, name: str) -> bytes:
        """classes and confidence follow the corrections; trees, network and disagreement never change."""
        if name == "classes":
            return self._classes(self.result["cls"])
        if name == "confidence":
            return _ramp((self.result["conf"] - 0.3) / 0.7, self.m.water, (0, 68, 148))
        with self.lock:
            if name not in self.fixed:
                if name in self.m.experts:
                    self.fixed[name] = self._classes(self.m.opinion(name))
                elif name == "disagreement":
                    v = np.clip(self.m.disagreement() / 0.5, 0, 1)
                    self.fixed[name] = _png(
                        np.dstack([np.full((*v.shape, 3), (232, 93, 20)), 255 * v]).astype(np.uint8)
                    )
                else:
                    raise ValueError(f"no layer {name}")
            return self.fixed[name]

    @staticmethod
    def _classes(cls: np.ndarray) -> bytes:
        lut = np.zeros((256, 4), np.uint8)
        for c in WATER_CLASSES:
            lut[c] = (*COLOURS[c], 255)
        return _png(lut[cls])

    def suggest(self, n: int) -> list:
        with self.lock:
            return self.m.suggest(min(max(n, 1), 50), self.discs).tolist()

    def export(self) -> dict:
        with self.lock:
            files = self.m.write(self.out, self.name)
            labels = Path(self.out) / f"{self.name}_labels.csv"
            self.discs.to_csv(labels, self.m.scene)
            return {"files": [str(p.resolve()) for p in (*files.values(), labels)]}


class Library:
    """The mosaics of a session: names, and a function for each that returns its engine."""

    KEEP = 2

    def __init__(self, sources: dict[str, Callable[[Callable], Engine]], out: str):
        self.names, self.sources, self.out = list(sources), list(sources.values()), out
        self.states: dict[int, State] = {}  # most recently used last
        self.labels: dict[int, Discs] = {}
        self.stage: dict[int, str] = {}
        self.lock, self.engine_lock = threading.Lock(), threading.Lock()

    def status(self, i: int) -> dict:
        """Ready, or the stage the engine is at. The first call for a mosaic starts the engine."""
        with self.lock:
            if i in self.states:
                self.states[i] = self.states.pop(i)
                return {"ready": True}
            if i not in self.stage:
                self.stage[i] = "waiting"
                threading.Thread(target=self._run, args=(i,), daemon=True).start()
            text = self.stage[i]
            if text.startswith("error"):
                del self.stage[i]  # the next request tries again
                raise ValueError(text[7:])
            return {"ready": False, "stage": text}

    def _run(self, i: int) -> None:
        def log(text):
            self.stage[i] = text

        with self.engine_lock:  # one engine at a time
            try:
                state = State(self.sources[i](log), self.names[i], self.out, self.labels.get(i))
            except Exception as e:  # shown on the page
                self.stage[i] = f"error: {e}"
                return
            with self.lock:
                self.states[i] = state
                self.stage.pop(i, None)
                while len(self.states) > self.KEEP:
                    old = next(iter(self.states))
                    self.labels[old] = self.states.pop(old).discs

    def get(self, i: int) -> State:
        with self.lock:
            if i not in self.states:
                raise LookupError("this mosaic is not open")
            return self.states[i]


def _handler(library: Library, port: int):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, body: bytes, kind: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, code: int = 200):
            self._send(json.dumps(_finite(data), allow_nan=False, default=float).encode(), "application/json", code)

        def _allowed(self) -> bool:
            # another web page must not be able to reach this server through a name that points here
            origin = self.headers.get("Origin")
            ok = self.headers.get("Host") in hosts and (origin is None or urlsplit(origin).netloc in hosts)
            if not ok:
                self._json({"error": "forbidden"}, 403)
            return ok

        def _answer(self, work):
            try:
                work()
            except LookupError as e:
                self._json({"error": str(e)}, 409)
            except (TypeError, ValueError) as e:
                self._json({"error": str(e)}, 400)

        def _scene(self) -> int:
            i = int(parse_qs(urlsplit(self.path).query).get("scene", ["0"])[0])
            if not 0 <= i < len(library.names):
                raise ValueError("no such mosaic")
            return i

        def do_GET(self):
            if self._allowed():
                self._answer(self._get)

        def _get(self):
            path = urlsplit(self.path).path
            if path == "/api/scenes":
                self._json({"scenes": library.names})
            elif path == "/api/info":
                self._json(library.get(self._scene()).info())
            elif path == "/api/photo.jpg":
                self._send(library.get(self._scene()).photo, "image/jpeg")
            elif path.startswith("/api/layer/") and path.endswith(".png"):
                self._send(library.get(self._scene()).layer(path[11:-4]), "image/png")
            else:
                f = STATIC / ("index.html" if path == "/" else Path(path).name)
                if f.is_file():
                    self._send(f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))
                else:
                    self._json({"error": "not found"}, 404)

        def do_POST(self):
            if not self._allowed():
                return
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY or not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._json({"error": "a JSON body of at most 5 MB is needed"}, 400)
            self._answer(lambda: self._post(json.loads(self.rfile.read(n) or b"{}")))

        def _post(self, data):
            path = urlsplit(self.path).path
            if path == "/api/open":
                self._json(library.status(self._scene()))
            elif path == "/api/labels":
                if not isinstance(data.get("discs"), list):
                    raise ValueError("discs: a list of [column, row, radius, class] is needed")
                self._json(library.get(self._scene()).update(data["discs"]))
            elif path == "/api/suggest":
                self._json({"places": library.get(self._scene()).suggest(int(data.get("n", 10)))})
            elif path == "/api/export":
                self._json(library.get(self._scene()).export())
            else:
                self._json({"error": "not found"}, 404)

    return Handler


def _finite(x):
    """JSON has no NaN: undefined shares become null."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_finite(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def make_server(sources: dict[str, Callable], out: str, port: int = 0) -> ThreadingHTTPServer:
    """``sources``: name of a mosaic -> function that takes a log function and returns its :class:`Engine`."""
    library = Library(sources, out)
    server = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    server.daemon_threads = True
    server.RequestHandlerClass = _handler(library, server.server_address[1])
    server.library = library
    return server


def serve(sources: dict[str, Callable], out: str, port: int, browser: bool = True) -> int:
    server = make_server(sources, out, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"posimap is open at {url}  (Ctrl-C to stop)", flush=True)
    if browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
