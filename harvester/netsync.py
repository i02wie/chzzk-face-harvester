"""외부 공유용 웹 갤러리 (Netlify) — 누끼 완성본을 자동으로 올려요.

설정은 프로그램 폴더의 netlify.json (업데이트해도 그대로, 깃허브에 안 올라감):
  {"site_id": "...", "token": "...", "code": "공유코드", "title": "갤러리 제목"}

  · 사진 목록 파일은 d/<sha256("cut-gallery|" + 공유코드)>.json, 사진 이름도 공유코드로 섞은 값
    → 사이트 주소만 알아서는 아무것도 못 찾고, 링크 끝의 #공유코드 가 있어야 보임
  · 바뀐 파일만 올림 (Netlify가 내용 지문(sha1)으로 이미 있는 건 건너뜀)
"""
from __future__ import annotations

import concurrent.futures as cf
import glob
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import cv2
import numpy as np

API = os.environ.get("NETLIFY_API", "https://api.netlify.com/api/v1")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONF = os.path.join(HERE, "netlify.json")
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
THUMB_W = 720


# ── 설정 ──────────────────────────────────────────────────

def load_conf() -> dict:
    try:
        with open(CONF, encoding="utf-8") as f:
            c = json.load(f)
    except (OSError, ValueError):
        return {}
    if c.get("title") == "용봉탕 컷 모음":          # 처음 설정 파일에 넣었던 제목 — 빼기로 함 (한 번만 정리)
        c.pop("title")
        try:
            save_conf(c)
        except OSError:
            pass
    return c


def save_conf(c: dict) -> None:
    with open(CONF + ".tmp", "w", encoding="utf-8") as f:
        json.dump(c, f, ensure_ascii=False, indent=1)
    os.replace(CONF + ".tmp", CONF)


def ready(c: dict | None = None) -> bool:
    c = c if c is not None else load_conf()
    return bool(c.get("site_id") and c.get("token") and c.get("code"))


ALIAS = "share"   # 미리보기(draft) 배포 주소 앞부분: share--사이트이름.netlify.app


def share_url(c: dict) -> str:
    # 무료 플랜은 '실제 배포(production)' 1번에 15크레딧(월 300) → 대신 0크레딧인 미리보기 배포를 고정 주소로 씀
    host = c.get("share_url") or f"https://{c.get('alias', ALIAS)}--{c.get('name', 'site')}.netlify.app"
    return f"{host.rstrip('/')}/#{urllib.parse.quote(c['code'])}"


def data_name(code: str) -> str:
    return hashlib.sha256(f"cut-gallery|{code}".encode()).hexdigest()


def _id(code: str, lib: str, file: str) -> str:
    return hashlib.sha1(f"{code}|{os.path.basename(lib)}|{file}".encode()).hexdigest()[:20]


# ── 올릴 파일 모으기 ──────────────────────────────────────

def _libs(root: str) -> list[str]:
    return sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(os.path.join(d, "_완성")))


def _include_tags() -> list[str]:
    try:
        import harvest  # noqa: F401  (프로그램 폴더에서 실행될 때)
        cfg = harvest.load_cfg()
    except Exception:
        try:
            import yaml
            with open(os.path.join(HERE, "config.default.yaml"), encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
        except Exception:
            cfg = {}
    return list(((cfg.get("web") or {}).get("include_tags")) or [])


def _picks(lib: str) -> dict:
    out = {}
    for pj in glob.glob(os.path.join(lib, "_cache", "*", "picks.json")):
        try:
            with open(pj, encoding="utf-8") as f:
                for p in json.load(f):
                    out[p["file"]] = p
        except (OSError, ValueError):
            pass
    return out


CROP_W = 900          # 사이트에서 자르기용 전체 그림 (긴 쪽)


def _thumb(src: str, dst: str, longest: int | None = None) -> None:
    img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError("읽기 실패")
    h, w = img.shape[:2]
    if longest:
        k = longest / max(h, w)
        if k < 1:
            img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    elif w > THUMB_W:
        img = cv2.resize(img, (THUMB_W, int(h * THUMB_W / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, 84])
    if not ok:
        raise RuntimeError("미리보기 만들기 실패")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".tmp", "wb") as f:
        f.write(buf.tobytes())
    os.replace(dst + ".tmp", dst)


def collect(root: str, c: dict) -> tuple[dict[str, str | bytes], list[dict]]:
    """반환: ({사이트 경로: 파일 경로 또는 내용}, 사진 목록)"""
    from . import finish
    code = c["code"]
    files: dict[str, str | bytes] = {
        "/index.html": os.path.join(WEB, "index.html"),
        "/jszip.min.js": os.path.join(WEB, "jszip.min.js"),     # '전부 받기' 압축용 (MIT, 외부 사이트 안 씀)
        "/__forms.html": os.path.join(WEB, "__forms.html"),     # 받는 사람 👍/👎 (Netlify 폼)
        "/robots.txt": b"User-agent: *\nDisallow: /\n",
        "/_headers": (b"/*\n  X-Robots-Tag: noindex, nofollow, noarchive\n  Referrer-Policy: no-referrer\n"
                      b"/d/*\n  Cache-Control: no-cache\n"),
    }
    items = []
    votes = load_votes(root)
    used = load_used(root)
    added = _load_json(_added_path(root))
    added0 = dict(added)
    for lib in _libs(root):
        out = os.path.join(lib, finish.OUT_DIR)
        info = finish.load_info(lib)
        picks = _picks(lib)
        tdir = os.path.join(lib, "_cache", "web")
        for fn in sorted(os.listdir(out)):
            if not fn.lower().endswith(".png"):
                continue
            src = os.path.join(out, fn)
            try:
                stt = os.stat(src)
            except OSError:
                continue
            iid = _id(code, lib, fn)
            th = os.path.join(tdir, iid + ".webp")
            if not os.path.exists(th) or os.path.getmtime(th) < stt.st_mtime:
                try:
                    _thumb(src, th)
                except Exception as e:
                    print(f"[웹] {fn} 미리보기 건너뜀: {e}")
                    continue
            rep, p = info.get(fn, {}), picks.get(fn, {})
            fw, fh = _png_size(src) or (0, 0)
            files[f"/i/{iid}.webp"] = th
            files[f"/f/{iid}.png"] = src
            # 사이트에서 다시 자르기용: 자르기 전 전체 그림 (누끼 원본 또는 원본 사진)을 작게
            cr = 0
            full = os.path.join(lib, fn) if rep.get("mode") == "orig" else finish.raw_path(lib, fn)
            if os.path.exists(full):
                rp = os.path.join(tdir, iid + "_r.webp")
                try:
                    if not os.path.exists(rp) or os.path.getmtime(rp) < os.path.getmtime(full):
                        _thumb(full, rp, CROP_W)
                    files[f"/r/{iid}.webp"] = rp
                    cr = int(os.path.getmtime(rp))
                except Exception:
                    cr = 0
            tags = [t for t in (p.get("tags") or []) if t not in ("모아둔것",)]
            pid = _id(code, lib, "pick:" + fn)               # 👍 전에 원본으로 올라가 있던 같은 사진
            if iid not in added:
                rawp = finish.raw_path(lib, fn)              # 누끼를 처음 만든 때 (다시 자르기로 안 바뀜)
                added[iid] = added.get(pid) or int(os.path.getmtime(rawp) if os.path.exists(rawp) else stt.st_mtime)
            items.append({"id": iid, "v": int(stt.st_mtime), "t": added[iid], "used": 1 if used.get(iid, used.get(pid)) else 0,
                          "name": fn, "lib": os.path.basename(lib),
                          "tags": tags, "star": 1 if rep.get("star") else 0, "q": rep.get("q"),
                          "mode": rep.get("mode", "cut"), "w": fw, "h": fh, "cr": cr, "box": rep.get("box"),
                          "up": votes.get(iid, {}).get("up", 0), "dn": votes.get(iid, {}).get("dn", 0)})
    # 👍 안 해도 사이트에 바로 올릴 태그 (config.yaml 의 web.include_tags) — 누끼 전이라 원본 크롭으로
    # 👍 했는데 누끼가 아직 없는 사진도 원본 크롭으로 먼저 올림 (누끼가 생기면 누끼로 바뀜)
    from . import taste
    include = set(_include_tags())
    if True:
        for lib in _libs(root) + [d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(os.path.join(d, "_cache"))
                                  and not os.path.isdir(os.path.join(d, "_완성"))]:
            done = set(os.listdir(os.path.join(lib, "_완성"))) if os.path.isdir(os.path.join(lib, "_완성")) else set()
            tdir = os.path.join(lib, "_cache", "web")
            try:
                fb = taste.load_feedback(lib)
            except Exception:
                fb = None
            for fn, p in sorted(_picks(lib).items()):
                tags = [t for t in (p.get("tags") or []) if t != "모아둔것"]
                if fn in done:
                    continue
                try:
                    v = taste.vote_of(fb, p["vod_id"], p["t"]) if fb is not None else 0.0
                except Exception:
                    v = 0.0
                if v < 0 or not ((set(tags) & include) or v >= 0.75):
                    continue
                src = os.path.join(lib, fn)
                if not os.path.exists(src):
                    continue
                iid = _id(code, lib, "pick:" + fn)
                th = os.path.join(tdir, iid + ".webp")
                st_m = os.path.getmtime(src)
                if not os.path.exists(th) or os.path.getmtime(th) < st_m:
                    try:
                        _thumb(src, th)
                    except Exception:
                        continue
                fw, fh = _png_size(src) or (0, 0)
                files[f"/i/{iid}.webp"] = th
                files[f"/f/{iid}.png"] = src
                added.setdefault(iid, int(st_m))
                items.append({"id": iid, "v": int(st_m), "t": added[iid], "used": 1 if used.get(iid) else 0,
                              "name": fn, "lib": os.path.basename(lib), "tags": tags,
                              "star": 0, "q": None, "mode": "orig", "w": fw, "h": fh,
                              "up": votes.get(iid, {}).get("up", 0), "dn": votes.get(iid, {}).get("dn", 0)})
    if added != added0:
        _save_json(_added_path(root), added)
    title = c.get("title") or ""                       # 제목은 netlify.json 에 "title" 을 직접 넣었을 때만
    data = {"title": title, "updated": datetime.now(timezone.utc).isoformat(), "items": items}
    files[f"/d/{data_name(code)}.json"] = json.dumps(data, ensure_ascii=False).encode()
    return files, items


def _png_size(path: str) -> tuple[int, int] | None:
    try:
        with open(path, "rb") as f:
            head = f.read(24)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
    except OSError:
        pass
    return None


# ── 받는 사람 👍/👎 (Netlify 폼으로 모인 것) ──────────────

def _votes_path(root: str) -> str:
    return os.path.join(root, "_웹", "votes.json")


def _used_path(root: str) -> str:
    return os.path.join(root, "_웹", "used.json")


def _added_path(root: str) -> str:
    return os.path.join(root, "_웹", "added.json")      # 사진이 사이트에 처음 올라간 시각 (최신순 정렬용)


def _load_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_json(path: str, d: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def load_used(root: str) -> dict:
    """사이트에서 '사용함' 체크된 사진 {id: 1} (누가 체크하든 모두에게 같게, 마지막에 누른 것 기준)"""
    return _load_json(_used_path(root))


def load_votes(root: str) -> dict:
    try:
        with open(_votes_path(root), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def fetch_votes(root: str, c: dict) -> bool:
    """사이트에서 누른 👍/👎를 가져와 사진별로 합침 (한 사람은 마지막에 누른 것만). 바뀌었으면 True."""
    latest: dict[tuple[str, str], tuple[str, int]] = {}
    used_last: dict[str, tuple[str, int]] = {}
    crop_last: dict[str, tuple[str, str]] = {}
    for page in range(1, 51):
        subs = _req("GET", f"{API}/sites/{c['site_id']}/submissions?per_page=100&page={page}", c["token"])
        if not subs:
            break
        for sub in subs:
            d = sub.get("data") or {}
            form = sub.get("form_name") or d.get("form-name")
            if d.get("bot-field"):
                continue
            if form == "crop":
                iid, when = str(d.get("id", ""))[:40], str(sub.get("created_at", ""))
                if iid and (iid not in crop_last or when >= crop_last[iid][0]):
                    crop_last[iid] = (when, str(d.get("box", ""))[:80])
                continue
            if form == "used":
                iid, when = str(d.get("id", ""))[:40], str(sub.get("created_at", ""))
                if iid and str(d.get("used", "")) in ("0", "1") and (iid not in used_last or when >= used_last[iid][0]):
                    used_last[iid] = (when, int(d["used"]))
                continue
            if form != "vote":
                continue
            iid, who = str(d.get("id", ""))[:40], str(d.get("who", ""))[:64]
            try:
                v = int(d.get("vote", 0))
            except ValueError:
                continue
            if not iid or not who or v not in (-1, 0, 1):
                continue
            when = str(sub.get("created_at", ""))
            if (who, iid) not in latest or when >= latest[(who, iid)][0]:
                latest[(who, iid)] = (when, v)
        if len(subs) < 100:
            break
    agg: dict[str, dict] = {}
    for (who, iid), (_, v) in latest.items():
        a = agg.setdefault(iid, {"up": 0, "dn": 0})
        if v == 1:
            a["up"] += 1
        elif v == -1:
            a["dn"] += 1
    agg = {k: v for k, v in agg.items() if v["up"] or v["dn"]}
    used = {k: 1 for k, (_, v) in used_last.items() if v}
    changed = False
    if agg != load_votes(root):
        _save_json(_votes_path(root), agg)
        changed = True
    if used != load_used(root):
        _save_json(_used_path(root), used)
        changed = True
    if crop_last and apply_crops(root, c, crop_last):
        changed = True
    return changed


def _crops_path(root: str) -> str:
    return os.path.join(root, "_웹", "crops_applied.json")


def parse_box(v: str):
    """'auto' 또는 'x0,y0,x1,y1' (0~1) → None(자동) / 리스트. 이상하면 예외."""
    if v == "auto":
        return None
    b = [float(x) for x in v.split(",")]
    if len(b) != 4 or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1) or b[2] - b[0] < 0.02 or b[3] - b[1] < 0.02:
        raise ValueError("bad box")
    return [round(x, 5) for x in b]


def apply_crops(root: str, c: dict, crop_last: dict) -> int:
    """공유 사이트에서 누가 다시 자른 것을 내 컴퓨터 완성본에 적용 (새로 들어온 것만). 적용한 개수."""
    from . import finish
    done = _load_json(_crops_path(root))
    todo = {k: v for k, v in crop_last.items() if done.get(k, "") < v[0]}
    if not todo:
        return 0
    where = {}
    for lib in _libs(root):
        for fn in os.listdir(os.path.join(lib, finish.OUT_DIR)):
            if fn.lower().endswith(".png"):
                where[_id(c["code"], lib, fn)] = (lib, fn)
    n = 0
    for iid, (when, box) in todo.items():
        done[iid] = when
        if iid not in where:
            continue
        lib, fn = where[iid]
        try:
            b = parse_box(box)
            if (finish.load_info(lib).get(fn) or {}).get("crop") == b:
                continue
            finish.update_info(lib, fn, crop=b)
            finish.render(lib, fn)
            n += 1
            print(f"[웹] 공유 사이트에서 다시 자른 것 적용: {fn}")
        except Exception as e:
            print(f"[웹] 공유 사이트 자르기 적용 못함 ({fn}): {e}")
    _save_json(_crops_path(root), done)
    return n


def votes_for_lib(lib: str) -> dict[str, dict]:
    """내 갤러리 표시용: {파일 이름: {"up": n, "dn": n}}"""
    c = load_conf()
    if not c.get("code"):
        return {}
    root = os.path.dirname(os.path.abspath(lib))
    votes, used = load_votes(root), load_used(root)
    if not votes and not used:
        return {}
    out = {}
    d = os.path.join(lib, "_완성")
    try:
        names = os.listdir(d)
    except OSError:
        return {}
    for fn in names:
        iid = _id(c["code"], lib, fn)
        v = dict(votes.get(iid) or {})
        if used.get(iid) or used.get(_id(c["code"], lib, "pick:" + fn)):
            v["used"] = 1
        if v:
            out[fn] = v
    return out


# ── Netlify에 올리기 ──────────────────────────────────────

_SHA_CACHE: dict[str, tuple[float, int, str]] = {}


def _sha1(v: str | bytes) -> str:
    if isinstance(v, bytes):
        return hashlib.sha1(v).hexdigest()
    st = os.stat(v)
    hit = _SHA_CACHE.get(v)
    if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
        return hit[2]
    h = hashlib.sha1()
    with open(v, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    _SHA_CACHE[v] = (st.st_mtime, st.st_size, h.hexdigest())
    return h.hexdigest()


def _req(method: str, url: str, token: str, body: bytes | None = None, ctype: str = "application/json",
         timeout: float = 60) -> dict:
    req = urllib.request.Request(url, data=body, method=method,
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": ctype,
                                          "User-Agent": "chzzk-face-harvester"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")[:200]
        if e.code == 401:
            raise RuntimeError("Netlify 키(토큰)가 맞지 않아요 — 메뉴 9에서 다시 넣어주세요") from None
        if e.code == 404:
            raise RuntimeError("Netlify 사이트를 찾을 수 없어요 (site_id 확인)") from None
        if e.code == 429:
            raise RuntimeError("Netlify 올리기 횟수 한도에 걸렸어요 (하루 약 100번) — 몇 시간 뒤 자동으로 다시 올려요") from None
        raise RuntimeError(f"Netlify 오류 {e.code}: {msg}") from None
    return json.loads(raw) if raw else {}


def deploy(c: dict, files: dict[str, str | bytes], verbose: bool = True) -> dict:
    digests = {path: _sha1(v) for path, v in files.items()}
    d = _req("POST", f"{API}/sites/{c['site_id']}/deploys", c["token"],
             json.dumps({"files": digests, "async": False, "draft": True,
                         "branch": c.get("alias", ALIAS)}).encode())
    did, need = d["id"], set(d.get("required") or [])
    todo, done_sha = [], set()
    for path, sha in digests.items():
        if sha in need and sha not in done_sha:
            todo.append(path)
            done_sha.add(sha)
    if verbose and todo:
        mb = sum(len(files[p]) if isinstance(files[p], bytes) else os.path.getsize(files[p]) for p in todo) / 1e6
        print(f"[웹] 새로 올릴 파일 {len(todo)}개 ({mb:.1f}MB)…")

    def put(path):
        v = files[path]
        body = v if isinstance(v, bytes) else open(v, "rb").read()
        enc = urllib.parse.quote(path.lstrip("/"))
        for attempt in range(4):
            try:
                _req("PUT", f"{API}/deploys/{did}/files/{enc}", c["token"], body, "application/octet-stream",
                     timeout=180)
                return
            except RuntimeError:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))

    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        for i, _ in enumerate(ex.map(put, todo), 1):
            if verbose and len(todo) > 20 and i % 50 == 0:
                print(f"[웹] 올리는 중… {i}/{len(todo)}")
    for _ in range(60):                                       # 반영될 때까지 잠깐 기다림
        st = _req("GET", f"{API}/deploys/{did}", c["token"])
        if st.get("state") in ("ready", "error"):
            if st.get("state") == "error":
                raise RuntimeError(f"Netlify 반영 실패: {st.get('error_message')}")
            return st
        time.sleep(2)
    return {"state": "processing"}


def _status_path(root: str) -> str:
    return os.path.join(root, "_웹", "sync_status.json")


def _status(root: str, ok: bool, n: int, error: str = "") -> None:
    st = _load_json(_status_path(root))
    now = time.time()
    log = [t for t in st.get("deploys", []) if now - t < 86400]
    if ok:
        log.append(now)
        st.update(last_ok=now, error="")
    else:
        st.update(last_fail=now, error=error)
    st.update(deploys=log, n=n, at=now)
    try:
        _save_json(_status_path(root), st)
    except OSError:
        pass


def status(root: str) -> dict:
    """공유 사이트 올리기 상태 (갤러리 위쪽에 보여줌)."""
    st = _load_json(_status_path(os.path.abspath(root)))
    return {"last_ok": st.get("last_ok"), "last_fail": st.get("last_fail"), "error": st.get("error", ""),
            "today": len([t for t in st.get("deploys", []) if time.time() - t < 86400]), "n": st.get("n")}


def sync(root: str, verbose: bool = True) -> int | None:
    """지금 한 번 올리기. 올린 사진 수 반환 (설정 안 돼 있으면 None)."""
    c = load_conf()
    if not ready(c):
        return None
    try:
        fetch_votes(root, c)
    except Exception as e:
        if verbose:
            print(f"[웹] 받는 사람 👍/👎 가져오기 건너뜀: {e}")
    files, items = collect(root, c)
    try:
        deploy(c, files, verbose)
    except Exception as e:
        _status(root, ok=False, error=str(e), n=len(items))
        raise
    _status(root, ok=True, n=len(items))
    if verbose:
        print(f"[웹] 외부 공유 갤러리 반영 완료: 사진 {len(items)}장 → {share_url(c)}")
    return len(items)


# ── 자동으로 올리기 (프로그램이 켜져 있는 동안) ─────────────

class AutoSync(threading.Thread):
    """완성본 폴더·설정이 바뀌면 자동으로 올림 (15분에 한 번까지 몰아서)."""

    def __init__(self, root: str, every: float = 60.0):
        super().__init__(daemon=True)
        self.root, self.every = os.path.abspath(root), every
        self.last_sig = None
        self.fail_note = 0.0

    def _sig(self):
        sig = []
        for lib in sorted(set(_libs(self.root)) | {d for d in glob.glob(os.path.join(self.root, "*"))
                                                    if os.path.isdir(os.path.join(d, "_cache"))}):
            out = os.path.join(lib, "_완성")
            try:
                for e in os.scandir(out):
                    if e.name.lower().endswith(".png"):
                        st = e.stat()
                        sig.append((lib, e.name, st.st_mtime, st.st_size))
            except OSError:
                pass
            for p in [os.path.join(lib, "_cache", "finish.json"), os.path.join(lib, "_cache", "feedback.json"),
                      _votes_path(self.root), _used_path(self.root)] \
                    + glob.glob(os.path.join(lib, "_cache", "*", "picks.json")):
                try:
                    sig.append((p, os.path.getmtime(p)))
                except OSError:
                    pass
        return hash(tuple(sorted(sig)))

    GAP = 15 * 60            # 자동 올리기는 15분에 한 번까지 (Netlify는 하루 올리기 횟수가 정해져 있음)
    DAILY = 80               # 하루 자동 올리기 최대 (메뉴 9는 따로)

    def run(self):
        last_votes, last_try = 0.0, 0.0
        while True:
            try:
                if ready():
                    if time.time() - last_votes > 120:          # 2분마다 받는 사람 👍/👎·사용함·자르기 확인
                        last_votes = time.time()
                        try:
                            fetch_votes(self.root, load_conf())
                        except Exception:
                            pass
                    s = self._sig()
                    today = status(self.root)["today"]
                    if s != self.last_sig and time.time() - last_try >= self.GAP and today < self.DAILY:
                        time.sleep(self.every)                # 여러 장이 연달아 바뀌면 한 번에
                        last_try = time.time()
                        s = self._sig()
                        n = sync(self.root, verbose=False)
                        self.last_sig = s
                        if n is not None:
                            print(f"[웹] 외부 공유 갤러리 업데이트 ({n}장)")
            except Exception as e:
                if time.time() - self.fail_note > 600:        # 같은 오류는 10분에 한 번만 알림
                    print(f"[웹] 외부 공유 갤러리 올리기 실패: {e}")
                    self.fail_note = time.time()
            time.sleep(self.every)


_AUTO: dict = {}


def start_auto(root: str) -> None:
    root = os.path.abspath(root)
    if root not in _AUTO:
        _AUTO[root] = AutoSync(root)
        _AUTO[root].start()
