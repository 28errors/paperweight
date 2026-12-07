"""Static file server that honours HTTP Range requests.

`python -m http.server` answers every request with a full 200 response and ignores
`Range`. Chrome's PDF viewer fetches a document in byte ranges and never renders if the
server ignores them, which is why a 2 KB test PDF displayed and the 9 MB paperweight.pdf
did not. This serves 206 Partial Content with a correct Content-Range, plus HEAD and
If-Modified-Since, so the built-in viewer streams the file the way it expects.

Usage:
    python tools/serve.py --dir web --port 8099
"""
import argparse
import os
import re
import sys
from email.utils import formatdate, parsedate_to_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


class Handler(BaseHTTPRequestHandler):
    server_version = "paperweight-serve/1.0"
    protocol_version = "HTTP/1.1"      # keep-alive; the viewer makes many requests

    def __init__(self, *a, directory=".", **kw):
        self.directory = Path(directory).resolve()
        super().__init__(*a, **kw)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _path(self):
        rel = self.path.split("?", 1)[0].split("#", 1)[0]
        rel = rel.lstrip("/") or "index.html"
        target = (self.directory / rel).resolve()
        # Refuse anything that escapes the served directory.
        if not str(target).startswith(str(self.directory)):
            return None
        if target.is_dir():
            target = target / "index.html"
        return target if target.is_file() else None

    def _common_headers(self, size, mtime):
        self.send_header("Content-Length", str(size))
        self.send_header("Last-Modified", formatdate(mtime, usegmt=True))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")

    def do_HEAD(self):
        target = self._path()
        if not target:
            self.send_error(404)
            return
        st = target.stat()
        self.send_response(200)
        self.send_header("Content-Type", self.guess_type(target))
        self._common_headers(st.st_size, st.st_mtime)
        self.end_headers()

    def do_GET(self):
        target = self._path()
        if not target:
            self.send_error(404)
            return

        st = target.stat()
        size, mtime = st.st_size, st.st_mtime

        # Conditional request support, so the viewer can revalidate cheaply.
        ims = self.headers.get("If-Modified-Since")
        if ims:
            try:
                if int(mtime) <= int(parsedate_to_datetime(ims).timestamp()):
                    self.send_response(304)
                    self.send_header("Last-Modified", formatdate(mtime, usegmt=True))
                    self.end_headers()
                    return
            except (TypeError, ValueError):
                pass

        rng = self.headers.get("Range")
        start, end = 0, size - 1
        partial = False

        if rng:
            m = RANGE_RE.fullmatch(rng.strip())
            if m:
                g1, g2 = m.group(1), m.group(2)
                if g1 == "" and g2:
                    # suffix range: last N bytes
                    start = max(0, size - int(g2))
                elif g1:
                    start = int(g1)
                    if g2:
                        end = min(int(g2), size - 1)
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                partial = True

        length = end - start + 1
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", self.guess_type(target))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self._common_headers(length, mtime)
        self.end_headers()

        with open(target, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(chunk)

    def guess_type(self, p: Path):
        ext = p.suffix.lower()
        return {
            ".html": "text/html; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".json": "application/json",
            ".css": "text/css; charset=utf-8",
            ".pdf": "application/pdf",
            ".png": "image/png",
            ".svg": "image/svg+xml",
        }.get(ext, "application/octet-stream")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="web")
    ap.add_argument("--port", type=int, default=8099)
    # 0.0.0.0, not 127.0.0.1. Under WSL, 127.0.0.1 is the Linux loopback, which Windows
    # cannot reach, so a browser on the host gets "connection refused" while the server is
    # demonstrably running. Binding all interfaces makes the port reachable from both.
    ap.add_argument("--bind", default="0.0.0.0")
    args = ap.parse_args()

    directory = args.dir
    handler = lambda *a, **kw: Handler(*a, directory=directory, **kw)  # noqa: E731
    srv = ThreadingHTTPServer((args.bind, args.port), handler)
    print(f"serving {directory} on http://{args.bind}:{args.port} (Range supported)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
