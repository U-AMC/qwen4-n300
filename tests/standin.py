"""Answers on the server's port while the card is used for tests, so that open chats keep their conversation. usage: standin.py PORT MINUTES"""
import sys, json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
msg = f"the server is down for card tests, back in about {sys.argv[2]} minutes"
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        n = int(self.headers.get("Content-Length") or 0); n and self.rfile.read(n)
        b = json.dumps({"status": "card tests", "error": {"message": msg, "type": "overloaded_error", "code": 503}}).encode(); self.send_response(503); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    do_POST = do_GET
ThreadingHTTPServer.allow_reuse_address = True; ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
