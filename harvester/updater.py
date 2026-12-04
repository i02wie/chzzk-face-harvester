"""GitHub에서 새 버전 받아 덮어쓰기 (Python만 있으면 됨, git 불필요).
사용자가 바꾼 config.yaml, 결과 폴더(library), 모델 파일은 건드리지 않는다."""
from __future__ import annotations

import io
import os
import shutil
import urllib.request
import zipfile

KEEP = {"config.yaml", "update_source.txt"}
KEEP_DIRS = {"library", "models", ".git", "__pycache__"}


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def update(root: str, quiet: bool = False) -> bool:
    src = _read(os.path.join(root, "update_source.txt"))
    src = next((ln.strip() for ln in src.splitlines() if ln.strip() and not ln.startswith("#")), "")
    if not src:
        if not quiet:
            print("업데이트 주소가 아직 없어요 (update_source.txt).")
        return False
    repo, _, branch = src.partition("@")
    branch = branch or "main"
    base = os.environ.get("HARVEST_UPDATE_BASE", "")
    ver_url = f"{base}/VERSION" if base else f"https://raw.githubusercontent.com/{repo}/{branch}/VERSION"
    zip_url = f"{base}/repo.zip" if base else f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}"
    remote = None
    if not base:
        # GitHub API로 먼저 (raw 주소는 몇 분씩 예전 버전을 보여줄 때가 있음)
        try:
            api = f"https://api.github.com/repos/{repo}/contents/VERSION?ref={branch}"
            req = urllib.request.Request(api, headers={"Accept": "application/vnd.github.raw",
                                                       "User-Agent": "chzzk-face-harvester"})
            with urllib.request.urlopen(req, timeout=8) as r:
                remote = r.read().decode().strip()
            req = urllib.request.Request(f"https://api.github.com/repos/{repo}/commits/{branch}",
                                         headers={"Accept": "application/vnd.github.sha",
                                                  "User-Agent": "chzzk-face-harvester"})
            with urllib.request.urlopen(req, timeout=8) as r:
                sha = r.read().decode().strip()
            if len(sha) == 40:
                zip_url = f"https://codeload.github.com/{repo}/zip/{sha}"   # 방금 올린 그 버전 그대로
        except Exception:
            remote = None
    if not remote:
        try:
            import time as _t
            with urllib.request.urlopen(f"{ver_url}?t={int(_t.time())}", timeout=8) as r:
                remote = r.read().decode().strip()
        except Exception as e:
            if not quiet:
                print(f"업데이트 확인 실패 (인터넷/저장소 확인): {e}")
            return False
    local = _read(os.path.join(root, "VERSION"))
    if remote == local:
        if not quiet:
            print(f"최신 버전이에요 ({local})")
        return False

    print(f"[업데이트] {local or '?'} → {remote} 받는 중…")
    with urllib.request.urlopen(zip_url, timeout=60) as r:
        data = r.read()
    z = zipfile.ZipFile(io.BytesIO(data))
    names = z.namelist()
    prefix = names[0].split("/")[0] + "/" if names and "/" in names[0] else ""
    n = 0
    for name in names:
        rel = name[len(prefix):]
        if not rel or rel.endswith("/"):
            continue
        parts = rel.split("/")
        if parts[0] in KEEP_DIRS or rel in KEEP:
            continue
        dst = os.path.join(root, *parts)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with z.open(name) as s, open(dst + ".tmp", "wb") as d:
            shutil.copyfileobj(s, d)
        os.replace(dst + ".tmp", dst)
        if rel.endswith((".command", ".sh")):
            os.chmod(dst, 0o755)
        n += 1
    print(f"[업데이트] 완료 ({n}개 파일). 바꿔둔 설정(config.yaml)과 결과 폴더는 그대로예요.")
    return True
