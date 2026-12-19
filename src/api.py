"""Tiny JSON HTTP API built on http.server (no external dependencies).

Run:  python3 src/api.py
Then: curl -X POST localhost:8000/recommend \
        -H 'Content-Type: application/json' \
        -d '{"user_id":"demo","liked_item_ids":["m1"],"k":3}'
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from recommender import UserProfile, load_items, recommend

ITEMS = load_items(Path(__file__).parent.parent / "data" / "items.json")


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 - http.server API
        if self.path == "/health":
            self._send_json({"status": "ok", "items": len(ITEMS)})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):  # noqa: N802
        if self.path != "/recommend":
            self._send_json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            user = UserProfile(
                user_id=str(data.get("user_id", "anonymous")),
                liked_item_ids=list(data.get("liked_item_ids", [])),
                tag_weights=dict(data.get("tag_weights", {})),
            )
            results = recommend(user, ITEMS, k=int(data.get("k", 5)))
            self._send_json({"user_id": user.user_id, "recommendations": results})
        except (ValueError, TypeError) as exc:
            self._send_json({"error": str(exc)}, 400)

    def log_message(self, *args):  # keep demo output clean
        pass


if __name__ == "__main__":
    print("Recommendation API on http://localhost:8000  (GET /health, POST /recommend)")
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
