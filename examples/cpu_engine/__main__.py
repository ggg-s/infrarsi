import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time

from .model import next_token


class Server(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

    def event(self, payload):
        self.wfile.write(("data: " + json.dumps(payload) + "\n\n").encode())
        self.wfile.flush()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        previous = body["prompt"].split()[-1]
        count = body["max_tokens"]
        for _ in range(count):
            previous = next_token(previous)
            if args.flush_ms:
                time.sleep(args.flush_ms / 1000)
            self.event({"choices": [{"text": " " + previous}]})
        self.event({"choices": [], "usage": {"completion_tokens": count}})
        self.wfile.write(b"data: [DONE]\n\n")


parser = argparse.ArgumentParser()
parser.add_argument("--host")
parser.add_argument("--port", type=int)
parser.add_argument("--flush-ms", type=int)
args = parser.parse_args()
ThreadingHTTPServer((args.host, args.port), Server).serve_forever()
