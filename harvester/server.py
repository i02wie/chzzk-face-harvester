"""갤러리용 작은 로컬 서버 (내 PC 안에서만, 127.0.0.1).
갤러리 사진을 보여주고, 👍/👎를 누르면 _cache/feedback.json 에 저장한다."""
from __future__ import annotations

import functools
import json
import os
import threading
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import queue

from . import taste

_SERVER: dict = {}


_THUMB_LOCK = threading.Lock()


def thumb_bytes(lib: str, src: str, size: int = 420) -> bytes:
    import hashlib
    import cv2
    import numpy as np
    st = os.stat(src)
    key = hashlib.sha1(f"{src}|{st.st_mtime_ns}|{st.st_size}|{size}".encode("utf-8")).hexdigest()[:20]
    d = os.path.join(lib, "_cache", "미리보기")
    path = os.path.join(d, key + ".webp")
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        pass
    img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError("읽지 못함")
    h, w = img.shape[:2]
    k = min(1.0, size / max(h, w))
    if k < 1:
        img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, 82])
    if not ok:
        raise RuntimeError("미리보기 만들기 실패")
    data = buf.tobytes()
    with _THUMB_LOCK:
        os.makedirs(d, exist_ok=True)
        with open(path + ".tmp", "wb") as f:
            f.write(data)
        os.replace(path + ".tmp", path)
    return data


_FOD_CACHE: dict = {}


def _fod_key(lib: str):
    from . import finish
    from . import netsync
    key = []
    for p in [os.path.join(lib, finish.OUT_DIR), os.path.join(lib, "_cache", "finish.json"),
              netsync._votes_path(os.path.dirname(os.path.abspath(lib))),
              netsync._used_path(os.path.dirname(os.path.abspath(lib)))]:
        try:
            key.append(os.stat(p).st_mtime_ns)
        except OSError:
            key.append(0)
    return tuple(key)


def finished_on_disk(lib: str) -> dict:
    """_완성 폴더에 실제로 있는 완성본 (작업자 유무와 상관없이). 바뀐 게 없으면 저장해 둔 결과 그대로."""
    try:
        k = _fod_key(lib)
    except Exception:
        k = None
    c = _FOD_CACHE.get(lib)
    if k is not None and c and c[0] == k:
        return {f: dict(v) for f, v in c[1].items()}
    out = _finished_on_disk(lib)
    if k is not None:
        _FOD_CACHE[lib] = (k, out)
    return {f: dict(v) for f, v in out.items()}


def _finished_on_disk(lib: str) -> dict:
    from . import finish
    out = {}
    d = os.path.join(lib, finish.OUT_DIR)
    try:
        from . import netsync
        ext = netsync.votes_for_lib(lib)          # 공유 사이트에서 받는 사람이 누른 👍/👎
    except Exception:
        ext = {}
    info = finish.load_info(lib)
    if os.path.isdir(d):
        for f in os.listdir(d):
            if f.lower().endswith(".png"):
                rep = info.get(f, {})
                try:
                    ver = int(os.path.getmtime(os.path.join(d, f)) * 1000)
                except OSError:
                    continue
                out[f] = {"st": "완성", "mic": rep.get("mic"), "warn": rep.get("warn"),
                          "mode": rep.get("mode", "cut"), "box": rep.get("box"), "manual": "crop" in rep,
                          "ver": ver, "raw": os.path.exists(finish.raw_path(lib, f)),
                          "q": rep.get("q"), "qp": rep.get("qp"), "star": bool(rep.get("star")),
                          "ext": ext.get(f)}
    return out


class FinishWorker(threading.Thread):
    """👍 누른 사진을 하나씩 완성본(마이크 지우기 + 누끼)으로 만드는 백그라운드 작업자."""

    def __init__(self, model_dir: str, cfg: dict):
        super().__init__(daemon=True)
        self.q: queue.Queue = queue.Queue()
        self.status: dict = {}          # (lib, file) -> "대기" / "만드는 중" / "실패: …"
        self.model_dir, self.cfg = model_dir, cfg
        self.fin = None
        self.retries: dict = {}
        self.lock = threading.Lock()
        self.start()
        threading.Thread(target=self._sweep, daemon=True).start()

    def _sweep(self):
        """2분마다 아직 누끼가 없는 👍(+공유 자동 태그) 사진을 다시 확인해 대기열에 넣음 (창을 껐다 켰거나 중간에 생긴 것)."""
        import time
        while True:
            time.sleep(120)
            root = _SERVER.get("root")
            if not root:
                continue
            try:
                for d in sorted(os.listdir(root)):
                    lib = os.path.join(root, d)
                    if os.path.isdir(os.path.join(lib, "_cache")):
                        queue_pending(lib, retry_failed=False)
            except Exception:
                pass

    def add(self, lib: str, file: str, retry_failed: bool = True) -> None:
        with self.lock:
            st = self.status.get((lib, file)) or ""
            if st in ("대기", "만드는 중") or (not retry_failed and st.startswith("실패")):
                return
            self.status[(lib, file)] = "대기"
        self.q.put((lib, file))

    def cancel(self, lib: str, file: str) -> None:
        from . import finish
        with self.lock:
            self.status.pop((lib, file), None)
        finish.remove_output(lib, file)

    def run(self):
        from . import finish
        try:                                      # 누끼 만드는 동안 다른 작업(브라우저 등)이 먼저 돌게
            from . import system
            system.lower_priority()
        except Exception:
            pass
        while True:
            lib, file = self.q.get()
            with self.lock:
                if self.status.get((lib, file)) != "대기":
                    continue                      # 그 사이 👍 취소됨
                self.status[(lib, file)] = "만드는 중"
            try:
                if self.fin is None:
                    print("\n[완성본] 👍 컷 자동 처리 준비 중… (처음 한 번은 AI 도구·모델 설치로 오래 걸려요)")
                    self.fin = finish.Finisher(self.model_dir, self.cfg)
                rep = finish.finish_one(self.fin, lib, file)
                # 만드는 사이에 👍를 취소했으면 완성본도 지움
                with self.lock:
                    cancelled = self.status.get((lib, file)) != "만드는 중"
                if cancelled:
                    finish.remove_output(lib, file)
                    continue
                msg = "마이크 지움 + 누끼" if rep["mic"] else ("누끼 (마이크 못 찾음)" if rep.get("mic_on") else "누끼")
                print(f"[완성본] ✓ {file} — {msg}" + (f"  ⚠ {rep['warn']}" if rep.get("warn") else ""))
                with self.lock:
                    self.status.pop((lib, file), None)
            except Exception as e:
                tries = self.retries.get((lib, file), 0)
                if tries < 1:                         # 한 번은 자동으로 다시
                    self.retries[(lib, file)] = tries + 1
                    print(f"[완성본] {file}: 문제가 생겨 다시 시도할게요 ({e})")
                    with self.lock:
                        self.status[(lib, file)] = "대기"
                    self.q.put((lib, file))
                    continue
                print(f"[완성본] ✗ {file}: {e}")
                with self.lock:
                    self.status[(lib, file)] = f"실패: {e}"

    def state(self, lib: str) -> dict:
        out = finished_on_disk(lib)
        with self.lock:
            for (l, f), st in self.status.items():
                if l == lib:
                    out[f] = {"st": st}
        return out


class _Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def end_headers(self):
        # 사진은 브라우저에 저장해 두고 다시 받지 않게 (예전엔 필터만 바꿔도 수백 장을 매번 다시 받아서 렉)
        q = urllib.parse.urlparse(self.path)
        if q.path.lower().endswith((".png", ".webp", ".jpg", ".jpeg")):
            self.send_header("Cache-Control", "max-age=604800" if "v=" in q.query else "no-cache")
        else:
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _thumb(self, u) -> bool:
        """/<스트리머>/_t/<파일> → 목록용 작은 미리보기 (가로세로 최대 420px, 처음 한 번 만들어 _cache/미리보기 에 보관)."""
        parts = urllib.parse.unquote(u.path).lstrip("/").split("/")
        if len(parts) < 3 or parts[1] != "_t" or any(x in ("", ".", "..") for x in parts):
            return False
        root = self.directory
        lib = os.path.join(root, parts[0])
        src = os.path.join(lib, *parts[2:])
        if not os.path.isdir(os.path.join(lib, "_cache")) or not os.path.isfile(src):
            self.send_error(404)
            return True
        try:
            data = thumb_bytes(lib, src)
        except Exception:
            self.send_error(500)
            return True
        self.send_response(200)
        self.send_header("Content-Type", "image/webp")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        return True

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if "/_t/" in u.path and self._thumb(u):
            return
        if u.path == "/api/finish":
            lib = urllib.parse.parse_qs(u.query).get("lib", [""])[0]
            root = self.directory
            w = _SERVER.get("worker")
            ok = lib and "/" not in lib and os.sep not in lib and os.path.isdir(os.path.join(root, lib, "_cache"))
            files = {}
            if ok:
                files = w.state(os.path.join(root, lib)) if w else finished_on_disk(os.path.join(root, lib))
            data = {"auto": w is not None, "files": files}
            try:
                from . import netsync
                if netsync.ready():
                    data["web"] = netsync.status(root)
            except Exception:
                pass
            out = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        super().do_GET()

    def _zip(self):
        """보이는 완성본들을 zip 하나로 (PNG라 압축 없이 묶기만)."""
        import io
        import zipfile
        from . import finish
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        lib = str(body.get("lib", ""))
        root = self.directory
        if not lib or "/" in lib or os.sep in lib or not os.path.isdir(os.path.join(root, lib, "_cache")):
            self.send_error(400)
            return
        out_dir = os.path.join(root, lib, finish.OUT_DIR)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            for f in body.get("files", []):
                f = str(f)
                if "/" in f or "\\" in f or f.startswith("."):
                    continue
                fp = os.path.join(out_dir, f)
                if os.path.isfile(fp):
                    z.write(fp, arcname=f)
        data = buf.getvalue()
        name = urllib.parse.quote(f"{lib}_완성본.zip")
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", f"attachment; filename=\"wansung.zip\"; filename*=UTF-8''{name}")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _bulk_dislike(self):
        """평가 안 한 사진들을 한꺼번에 👎 (= 갤러리에서 지우기). 이미 평가한 사진은 건드리지 않음."""
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            root = self.directory
            lib, files = str(body["lib"]), [str(f) for f in body["files"]]
            if (os.sep in lib or "/" in lib or lib.startswith(".")
                    or not os.path.isdir(os.path.join(root, lib, "_cache"))
                    or any("/" in f or "\\" in f or f.startswith(".") for f in files)):
                raise ValueError("잘못된 요청")
            libp = os.path.join(root, lib)
            done = set(taste.save_unrated_votes(libp, files, -1.0))
            from . import trash
            removed = trash.remove_picks(libp, lambda p: p.get("file") in done) if done else 0
            out = json.dumps({"ok": True, "voted": sorted(done), "removed": removed}, ensure_ascii=False).encode()
            self.send_response(200)
        except Exception as e:
            out = json.dumps({"error": str(e)}, ensure_ascii=False).encode()
            self.send_response(400)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def _fin_edit(self):
        """완성본 고치기: 원본으로 두기 / 누끼로 되돌리기 / 직접 자르기 / 자동 자르기."""
        from . import finish
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            root = self.directory
            lib, file = str(body["lib"]), str(body["file"])
            if (os.sep in lib or "/" in lib or lib.startswith(".") or "/" in file or "\\" in file
                    or file.startswith(".") or not os.path.isdir(os.path.join(root, lib, "_cache"))):
                raise ValueError("잘못된 요청")
            libp = os.path.join(root, lib)
            if not os.path.exists(os.path.join(libp, finish.OUT_DIR, file)):
                raise ValueError("완성본이 없어요")
            kw = {}
            if "mode" in body:
                if body["mode"] not in ("cut", "orig"):
                    raise ValueError("잘못된 요청")
                kw["mode"] = body["mode"]
                kw["crop"] = None                 # 모드를 바꾸면 자르기는 자동으로 (원본은 전체)
            if "crop" in body:
                c = body["crop"]
                if c == "auto":
                    kw["crop"] = None
                else:
                    c = [float(v) for v in c]
                    if len(c) != 4 or not (0 <= c[0] < c[2] <= 1 and 0 <= c[1] < c[3] <= 1):
                        raise ValueError("자를 영역이 이상해요")
                    kw["crop"] = [round(v, 5) for v in c]
            if "star" in body:                    # ⭐ 베스트: 그림은 그대로, 표시만
                finish.update_info(libp, file, star=True if body["star"] else None)
                out = json.dumps({"ok": True, "st": finished_on_disk(libp).get(file)}, ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            if kw.get("mode") == "cut" and not finish.ensure_raw(libp, file):
                raise ValueError("누끼 원본이 없어요 — 👍를 껐다 다시 눌러 새로 만들어주세요")
            finish.update_info(libp, file, **kw)
            finish.render(libp, file)
            out = json.dumps({"ok": True, "st": finished_on_disk(libp).get(file)}, ensure_ascii=False).encode()
            self.send_response(200)
        except Exception as e:
            out = json.dumps({"error": str(e)}, ensure_ascii=False).encode()
            self.send_response(400)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_POST(self):
        if urllib.parse.urlparse(self.path).path == "/api/fin_edit":
            self._fin_edit()
            return
        if urllib.parse.urlparse(self.path).path == "/api/zip":
            self._zip()
            return
        if urllib.parse.urlparse(self.path).path == "/api/bulk_dislike":
            self._bulk_dislike()
            return
        if urllib.parse.urlparse(self.path).path != "/api/vote":
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            root = self.directory
            lib, file, vote = str(body["lib"]), str(body["file"]), float(body["vote"])
            # 라이브러리 폴더 바로 아래 스트리머 폴더 / 그 안의 파일 이름만 허용
            if (os.sep in lib or "/" in lib or lib.startswith(".") or "/" in file or "\\" in file
                    or file.startswith(".") or vote not in (-1.0, 0.0, 0.5, 1.0)
                    or not os.path.isdir(os.path.join(root, lib, "_cache"))):
                raise ValueError("잘못된 요청")
            res = taste.save_vote(os.path.join(root, lib), file, vote)
            if res is None:
                raise ValueError("사진을 찾지 못함")
            w = _SERVER.get("worker")
            if w is not None:
                if vote >= 0.75:                     # 👍만 완성본 (🤷 애매는 안 만듦)
                    w.add(os.path.join(root, lib), file)
                else:
                    w.cancel(os.path.join(root, lib), file)
            elif vote < 0.75:                        # 👍 취소 → 완성본도 빼기
                from . import finish
                finish.remove_output(os.path.join(root, lib), file)
            if vote < 0:                             # 👎 → 갤러리·결과 폴더에서 빼기 (평가 기록은 학습용으로 남김)
                from . import trash
                res["removed"] = trash.remove_file(os.path.join(root, lib), file)
            out = json.dumps(res).encode()
            self.send_response(200)
        except Exception as e:
            out = json.dumps({"error": str(e)}, ensure_ascii=False).encode()
            self.send_response(400)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def start(root: str, model_dir: str | None = None, cfg: dict | None = None) -> str:
    """root(library 폴더)를 서비스하는 서버를 한 번만 띄우고 주소를 돌려줌.
    model_dir·cfg를 주고 설정의 finish.auto가 켜져 있으면 👍 자동 완성본 작업자도 띄움."""
    root = os.path.abspath(root)
    if model_dir and cfg is not None and (cfg.get("finish") or {}).get("auto", True) and not _SERVER.get("worker"):
        _SERVER["worker"] = FinishWorker(model_dir, cfg)
    if _SERVER.get("root") == root:
        return _SERVER["url"]
    os.makedirs(root, exist_ok=True)
    handler = functools.partial(_Handler, directory=root)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _SERVER.update(root=root, url=f"http://127.0.0.1:{srv.server_address[1]}", srv=srv)
    return _SERVER["url"]


def queue_pending(lib: str, retry_failed: bool = True) -> int:
    """👍 받았는데 완성본이 없는 사진을 작업자에 넣음."""
    from . import finish
    w = _SERVER.get("worker")
    if not w:
        return 0
    files = finish.pending(lib, w.cfg)
    for f in files:
        w.add(os.path.abspath(lib), f, retry_failed)
    return len(files)


def gallery_url(root: str, lib: str, model_dir: str | None = None, cfg: dict | None = None) -> str:
    base = start(root, model_dir, cfg)
    return f"{base}/{urllib.parse.quote(os.path.basename(os.path.abspath(lib)))}/index.html"
