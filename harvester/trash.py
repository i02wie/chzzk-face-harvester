"""👎 받은 컷 정리: 갤러리·결과 폴더에서 빼고 _cache/삭제됨 으로 옮김.

- 원본(모아둔 사진 폴더, 받은 방송 영상)은 건드리지 않음
- 평가 기록(feedback.json)은 남겨서 '이런 컷은 싫어함' 취향 학습에 계속 씀
- 같은 사진을 다시 가져오거나 다시 고를 때도 빠지도록 기록 (deleted.json)
"""
from __future__ import annotations

import glob
import json
import os
import shutil

TRASH = os.path.join("_cache", "삭제됨")


def _deleted_path(lib: str) -> str:
    return os.path.join(lib, TRASH, "deleted.json")


def load_deleted(lib: str) -> list[dict]:
    try:
        with open(_deleted_path(lib), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def deleted_sources(lib: str) -> set[str]:
    return {os.path.normcase(os.path.abspath(d["source"])) for d in load_deleted(lib) if d.get("source")}


def _move(lib: str, rel: str | None) -> None:
    if not rel:
        return
    src = os.path.join(lib, rel)
    if os.path.exists(src):
        dst = os.path.join(lib, TRASH, rel.replace("/", "_").replace("\\", "_"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            os.remove(dst)
        shutil.move(src, dst)


def remove_picks(lib: str, match) -> int:
    """match(pick) 가 True 인 컷들을 갤러리에서 빼고 파일은 삭제됨 폴더로. 뺀 개수 반환."""
    from .finish import OUT_DIR, save_info
    removed = []
    for pj in glob.glob(os.path.join(lib, "_cache", "*", "picks.json")):
        with open(pj, encoding="utf-8") as f:
            picks = json.load(f)
        keep = []
        for p in picks:
            if match(p):
                _move(lib, p.get("file"))
                _move(lib, p.get("full_file"))
                _move(lib, f"{OUT_DIR}/{p['file']}")
                _move(lib, f"_cache/누끼원본/{p['file']}")
                save_info(lib, p["file"], None)
                removed.append({"vod_id": p["vod_id"], "t": p["t"], "file": p["file"], "source": p.get("source")})
            else:
                keep.append(p)
        if len(keep) != len(picks):
            with open(pj + ".tmp", "w", encoding="utf-8") as f:
                json.dump(keep, f, ensure_ascii=False, indent=1)
            os.replace(pj + ".tmp", pj)
    if removed:
        d = load_deleted(lib) + removed
        os.makedirs(os.path.dirname(_deleted_path(lib)), exist_ok=True)
        with open(_deleted_path(lib), "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
    return len(removed)


def remove_file(lib: str, file: str) -> int:
    return remove_picks(lib, lambda p: p.get("file") == file)


def purge_disliked(lib: str) -> int:
    """이미 👎 눌러둔 컷들을 한 번에 정리."""
    from .taste import load_feedback, vote_of
    fb = load_feedback(lib)
    return remove_picks(lib, lambda p: vote_of(fb, p["vod_id"], p["t"]) < 0)
