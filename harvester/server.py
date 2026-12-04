"""갤러리용 작은 로컬 서버 (내 PC 안에서만, 127.0.0.1).
갤러리 사진을 보여주고, 👍/👎를 누르면 _cache/feedback.json 에 저장한다."""
from __future__ import annotations

import functools
import json
import os
import threading
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from . import taste

_SERVER: dict = {}


class _Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self):
        if urllib.parse.urlparse(self.path).path != "/api/vote":
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            root = self.directory
            lib, file, vote = str(body["lib"]), str(body["file"]), int(body["vote"])
            # 라이브러리 폴더 바로 아래 스트리머 폴더 / 그 안의 파일 이름만 허용
            if (os.sep in lib or "/" in lib or lib.startswith(".") or "/" in file or "\\" in file
                    or file.startswith(".") or vote not in (-1, 0, 1)
                    or not os.path.isdir(os.path.join(root, lib, "_cache"))):
                raise ValueError("잘못된 요청")
            res = taste.save_vote(os.path.join(root, lib), file, vote)
            if res is None:
                raise ValueError("사진을 찾지 못함")
            out = json.dumps(res).encode()
            self.send_response(200)
        except Exception as e:
            out = json.dumps({"error": str(e)}, ensure_ascii=False).encode()
            self.send_response(400)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def start(root: str) -> str:
    """root(library 폴더)를 서비스하는 서버를 한 번만 띄우고 주소를 돌려줌."""
    root = os.path.abspath(root)
    if _SERVER.get("root") == root:
        return _SERVER["url"]
    os.makedirs(root, exist_ok=True)
    handler = functools.partial(_Handler, directory=root)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _SERVER.update(root=root, url=f"http://127.0.0.1:{srv.server_address[1]}", srv=srv)
    return _SERVER["url"]


def gallery_url(root: str, lib: str) -> str:
    base = start(root)
    return f"{base}/{urllib.parse.quote(os.path.basename(os.path.abspath(lib)))}/index.html"
