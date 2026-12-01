"""A small local reverse proxy that sits between the client and the tunnel.

It exists so the guard knows, exactly, when the last piece of real work was
asked for. Only POST requests count as work: a client that polls GET /v1/models
every few seconds must not keep a paid GPU alive forever.
"""
from __future__ import annotations

import http.client
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
        "transfer-encoding", "upgrade", "content-length", "host"}
MAX_BODY = 256 * 1024 * 1024  # a request larger than this is a mistake, not a prompt


class Activity:
    def __init__(self):
        self._lock = threading.Lock()
        self.inflight = 0
        self.requests = 0
        self.last = time.time()  # wall clock on purpose: a laptop asleep for an hour was idle for an hour

    def begin(self):
        with self._lock:
            self.inflight += 1
            self.requests += 1
            self.last = time.time()

    def touch(self):
        self.last = time.time()

    def end(self):
        with self._lock:
            self.inflight = max(0, self.inflight - 1)
            self.last = time.time()

    def idle_for(self, now: float | None = None) -> float:
        with self._lock:
            if self.inflight:
                return 0.0
            return max(0.0, (now or time.time()) - self.last)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet: the guard prints its own lines
        pass

    def _forward(self):
        srv = self.server
        counted = self.command == "POST"
        if counted:
            srv.activity.begin()
        conn, started = None, False
        try:
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n > MAX_BODY:
                self.send_error(413, "request body too large")
                return
            if n < 0 or self.headers.get("Transfer-Encoding"):
                self.send_error(411, "send a Content-Length body")
                return
            body = self.rfile.read(n) if n else None
            headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP}
            headers["Host"] = f"127.0.0.1:{srv.upstream_port}"
            headers["Connection"] = "close"
            conn = http.client.HTTPConnection("127.0.0.1", srv.upstream_port, timeout=srv.upstream_timeout)
            conn.request(self.command, self.path, body=body, headers=headers)
            r = conn.getresponse()
            self.send_response(r.status, r.reason)
            for k, v in r.getheaders():
                if k.lower() not in _HOP:
                    self.send_header(k, v)
            length = r.getheader("Content-Length")
            if length is not None and not r.chunked:
                self.send_header("Content-Length", length)
            self.send_header("Connection", "close")
            self.end_headers()
            started = True
            self.close_connection = True
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
                if counted:
                    srv.activity.touch()
        except (OSError, http.client.HTTPException) as e:
            if not started:
                try:
                    self.send_error(502, f"g4guard: the model server did not answer ({type(e).__name__})")
                except OSError:
                    pass
            self.close_connection = True
        finally:
            if conn is not None:
                conn.close()
            if counted:
                srv.activity.end()

    do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = do_HEAD = _forward


class Proxy:
    def __init__(self, listen_port: int, upstream_port: int, upstream_timeout: float = 900.0):
        self.activity = Activity()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", listen_port), _Handler)  # raises if the port is taken
        self.httpd.daemon_threads = True
        self.httpd.activity = self.activity
        self.httpd.upstream_port = upstream_port
        self.httpd.upstream_timeout = upstream_timeout
        self.port = self.httpd.server_address[1]
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)

    def start(self):
        self._thread.start()

    def set_upstream(self, port: int):
        self.httpd.upstream_port = port

    def stop(self):
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        except OSError:
            pass
