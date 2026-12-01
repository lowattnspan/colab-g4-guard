#!/usr/bin/env python3
"""A stand-in for the tunnel plus the model server, for tests.

  --dir D   control folder: it refuses to start while D/refuse exists, and it exits
            (deleting the file) when D/die appears. D/malform makes every 5th tool
            call carry broken JSON arguments.
It plays a tiny scripted agent so the benchmark can be tested without a model.
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CALLS = {"n": 0}


def reply_for(body, ctl):
    msgs = body.get("messages", [])
    tools = [t["function"]["name"] for t in body.get("tools", [])]
    if not tools:
        return {"role": "assistant", "content": "hello from the fake model"}
    last_next, total = None, 0
    for m in msgs:
        text = m.get("content") or ""
        if m.get("role") == "user":
            hit = re.search(r"start at (\S+\.txt)", text)
            last_next = hit.group(1) if hit else last_next
        if m.get("role") == "tool":
            hit = re.search(r"value: (-?\d+)", text)
            total += int(hit.group(1)) if hit else 0
            nxt = re.search(r"next: (\S+)", text)
            if nxt:
                last_next = nxt.group(1)
    if "read_file" in tools and last_next and last_next != "END":
        name, args = "read_file", json.dumps({"path": last_next})
    elif "submit_sum" in tools and last_next == "END":
        name, args = "submit_sum", json.dumps({"total": total})
    else:
        name, args = tools[0], json.dumps({"city": "Paris"})
    CALLS["n"] += 1
    if ctl and os.path.exists(os.path.join(ctl, "malform")) and CALLS["n"] % 5 == 0:
        args = args[:-1]  # a truncated object: the classic malformed tool call
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": f"call_{CALLS['n']}", "type": "function", "function": {"name": name, "arguments": args}}]}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            self._json({"object": "list", "data": [{"id": "fake-model", "object": "model"}]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if body.get("sleep"):
            time.sleep(float(body["sleep"]))
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for piece in ("one", "two", "three"):
                data = f'data: {json.dumps({"choices": [{"delta": {"content": piece}}]})}\n\n'.encode()
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()
                time.sleep(0.15)
            done = b"data: [DONE]\n\n"
            self.wfile.write(f"{len(done):x}\r\n".encode() + done + b"\r\n0\r\n\r\n")
            return
        self._json({"id": "x", "object": "chat.completion", "model": body.get("model"),
                    "choices": [{"index": 0, "message": reply_for(body, self.server.ctl), "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--dir")
    a = ap.parse_args()
    if a.dir and os.path.exists(os.path.join(a.dir, "refuse")):
        return 1
    httpd = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    httpd.daemon_threads = True
    httpd.ctl = a.dir
    if a.dir:
        def reaper():
            die = os.path.join(a.dir, "die")
            while not os.path.exists(die):
                time.sleep(0.05)
            os.remove(die)
            os._exit(1)
        threading.Thread(target=reaper, daemon=True).start()
    httpd.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
