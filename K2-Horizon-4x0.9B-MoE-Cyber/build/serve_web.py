"""Serve web/ locally with the same cross-origin isolation headers the HF Space sends.

  python scripts/serve_web.py [PORT] [EXTRA_DIR]   # EXTRA_DIR is served under /local/ (test GGUF shards)
Open http://localhost:PORT/  (default port 8771; not 4173, which a vinyl-player service worker owns)
"""
import functools, http.server, os, sys

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8771
EXTRA = sys.argv[2] if len(sys.argv) > 2 else None
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")


class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def translate_path(self, path):
        if EXTRA and path.startswith("/local/"):
            return os.path.join(EXTRA, os.path.basename(path.split("?")[0]))
        return super().translate_path(path)

    def log_message(self, *a):
        pass


H.extensions_map[".wasm"] = "application/wasm"
H.extensions_map[".js"] = "text/javascript"
print(f"serving {os.path.abspath(WEB)} on http://localhost:{PORT}/", flush=True)
http.server.ThreadingHTTPServer(("127.0.0.1", PORT), functools.partial(H, directory=WEB)).serve_forever()
